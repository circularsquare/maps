// Reads a "Download diagnostics" file (?diagnostics=1, notes/T-4206.md) and prints each edit's wait to trips calculated,
// then the demand passes, restarts, zones and the calls it counted instead of logging.
//   node trainworld/tools/diag_report.mjs <file.json> [--dist folder] [--session N] [--events] [--extract-save out.save]
// --session N reads the Nth previous session (0 is the newest) instead of the current one; --events adds every event.
import { join } from 'node:path';
import { createSourceMapper } from './bench_gate.mjs';
import { readFileSync, readdirSync, writeFileSync } from 'node:fs';

const args = process.argv.slice(2);
const flag = (name) => (args.includes(name) ? args[args.indexOf(name) + 1] : undefined);
const file = args.find((a, i) => !a.startsWith('--') && !['--extract-save', '--session', '--dist'].includes(args[i - 1]));
if (!file) { console.error('usage: node trainworld/tools/diag_report.mjs <file.json> [--dist folder] [--session N] [--events] [--extract-save out.save]'); process.exit(2); }
const report = JSON.parse(readFileSync(file, 'utf8'));
if (flag('--extract-save')) {
  if (!report.save) { console.error('no save in this file'); process.exit(1); }
  writeFileSync(flag('--extract-save'), Buffer.from(report.save.base64, 'base64'));
  console.log(`save written: ${flag('--extract-save')} (${report.save.bytes} bytes)`);
}
const sessionAt = flag('--session');
const session = sessionAt === undefined ? report.current : report.previous?.[Number(sessionAt)];
if (!session) { console.error('no such session'); process.exit(1); }
const events = [...session.events].sort((a, b) => a.at - b.at);
const t0 = session.started;
const rel = (at) => ((at - t0) / 1000).toFixed(1).padStart(7) + 's';
const sec = (ms) => (ms / 1000).toFixed(1) + ' s';
const find = (re, from = 0, pred = () => true) => events.find((e) => e.at >= from && re.test(e.event) && pred(e));
const m = session.metadata ?? {};
console.log(`session ${session.id.slice(0, 8)}  version ${m.version ?? '?'} ${m.channel ?? 'channel ?'}  build ${m.build}  cores ${m.cores}  memory ${m.memoryGB} GB  recorded ${sec(session.updated - session.started)} (${events.length} events)`);
console.log(`save in file: ${report.save ? Math.round(report.save.bytes / 1024) + ' KB (--extract-save)' : 'none'}   exported ${new Date(report.exported).toISOString()}`);
if (report.invariants) {
  if (!report.invariants.on) console.log('banners: banner check off');
  else if (!report.invariants.rows?.length) console.log('banners: no banners');
  else {
    console.log('banners:');
    for (const r of report.invariants.rows) {
      const w = r.worst;
      const sz = w?.size ? `${Number(w.size.value).toFixed(2)} ${w.size.unit}` : '';
      const when = r.opening ? 'since opening' : 'found later';
      const where = [w?.line != null ? `line ${w.line}${w.name ? ` "${w.name}"` : ''}` : '', w?.node != null ? `node ${w.node}` : ''].filter(Boolean).join(', ');
      console.log(`  ${r.inv}${r.cause ? ' ' + r.cause : ''} (${when}, x${r.count}): ${[sz, where, w?.detail].filter(Boolean).join(', ')}`);
    }
  }
}
const counts = Object.entries(session.counts ?? {});
if (counts.length) console.log('counted, not logged: ' + counts.map(([k, v]) =>
  `${k} x${v.n}` + (v.maxMs ? ` (slowest ${v.maxMs} ms)` : '')).join(', '));

function scriptNames(dist) {
  const mapper = createSourceMapper(dist);
  const files = readdirSync(join(dist, 'assets')).filter(f => f.endsWith('.js')).map(f => 'assets/' + f);
  const stem = f => f.replace(/-[\w-]{8}\.js$/, '.js');
  const matches = new Map();
  return ({ file, position }) => {
    if (!file) return;
    if (!matches.has(file)) {
      const candidates = files.includes(file) ? [file] : files.filter(f => stem(f) === stem(file));
      if (candidates.length > 1) throw new Error(`ambiguous source map for ${file}: ${candidates.join(', ')}`);
      const [actual] = candidates;
      if (actual && actual !== file) console.log(`  different build hash: ${file} -> ${actual}`);
      matches.set(file, actual);
    }
    const actual = matches.get(file);
    return actual && mapper.resolveOffset(actual, position)?.formatted;
  };
}

function activity(d) {
  return [d.moving ? 'moving' : 'still', ...(d.calculating ? ['calculating'] : []),
    ...(d.tool !== 'select' ? ['tool armed'] : [])];
}

const minutes = events.filter(e => e.event === 'frame-minute');
const slow = events.filter(e => e.event === 'frame-slow');
const frameGaps = events.filter(e => e.event === 'frame-gap');
const missing = 'not recorded';
const projection = d => d.globe == null ? missing : d.globe ? 'globe' : 'flat';
function view(d) {
  return `colour=${d.colour ?? missing} projection=${projection(d)} globeOn=${d.globeOn ?? missing} focus=${d.focus ?? missing}`;
}
function gapSummary() {
  const changes = events.filter(e => e.event === 'page-focus');
  if (changes.length) {
    let away = 0;
    for (const [i, e] of changes.entries()) {
      if (!e.detail.focus) away += (changes[i + 1]?.at ?? session.updated) - e.at;
    }
    const gaps = frameGaps.filter(e => e.detail.focus === false);
    console.log(`  without focus: ${sec(away)}, ${gaps.length} gap${gaps.length === 1 ? '' : 's'} (${sec(gaps.reduce((n, e) => n + e.detail.gap, 0))})`);
  } else console.log('  without focus: ' + missing);
  const totals = new Map();
  const add = (key, ms) => totals.set(key, (totals.get(key) ?? 0) + ms);
  for (const { detail: d } of frameGaps) {
    add('colour ' + (d.colour ?? missing), d.gap);
    add('projection ' + projection(d), d.gap);
    if (!d.parts) add('part ' + missing, d.gap);
    else {
      for (const [name, [ms]] of Object.entries(d.parts)) add('part ' + name, ms);
      add('part rest', Math.max(0, d.gap - (d.partMs ?? Object.values(d.parts).reduce((sum, [ms]) => sum + ms, 0))));
    }
  }
  if (totals.size) console.log('  Gap time by colour, projection and part (nested parts overlap)');
  for (const [key, ms] of [...totals].sort()) console.log(`    ${key}  ${ms.toFixed(1)} ms`);
}
function coveredMs(end, gap) {
  // Long frames are sorted by start time, even when the browser delivered them late.
  let cursor = end - gap, covered = 0;
  for (const { at, detail } of slow) {
    if (at >= end) break;
    const to = Math.min(end, at + detail.duration);
    covered += Math.max(0, to - Math.max(cursor, at));
    cursor = Math.max(cursor, to);
  }
  return covered;
}

if (minutes.length || slow.length || frameGaps.length) {
  console.log(`\nFRAMES  ${slow.length} long frames retained. Minutes by gaps over 50 ms, activity at end`);
  for (const { at, detail: d } of minutes.sort((a, b) => b.detail.over50 - a.detail.over50)) {
    console.log(`  ${rel(at)}  ${sec(d.elapsed)}  ${d.frames} frames  >25/33/50/100 ms ${d.over25}/${d.over33}/${d.over50}/${d.over100}`
      + `  median ${d.median.toFixed(1)} worst ${d.worst.toFixed(1)} ms  hide/back/jump ${d.hide}/${d.back}/${d.jump}`
      + `  ${activity(d).join(', ')} ${d.tool} ${d.panel} demand=${d.demand} zoom=${d.zoom} speed=${d.speed}`
      + `${d.paused ? ' paused' : ''}${d.loading ? ' loading' : ''} lines=${d.lines} trains=${d.trains} ${view(d)}`);
  }
  gapSummary();
  console.log(`  ${frameGaps.length} gaps over 50 ms kept. The longest, with changes since the previous kept gap and page totals`);
  const rows = frameGaps.map(({ at, detail }, i) => ({ at, detail, prev: frameGaps[i - 1]?.detail }));
  for (const { at, detail: d, prev } of rows.sort((a, b) => b.detail.gap - a.detail.gap).slice(0, 15)) {
    const covered = coveredMs(at, d.gap);
    const parts = d.parts ? Object.entries(d.parts).map(([name, [ms, n]]) => `${name} ${ms.toFixed(1)} ms x${n}`).join(', ') || 'none' : missing;
    const mb = bytes => (bytes / 1e6).toFixed(2);
    console.log(`  ${rel(at)}  gap ${d.gap.toFixed(0)} ms, ${covered.toFixed(0)} ms covered by long frames, ${(d.gap - covered).toFixed(0)} ms not known`
      + `  ${activity(d).join(', ')} zoom=${d.zoom} speed=${d.speed}`
      + `${d.paused ? ' paused' : ''} at ${String(Math.floor(d.gameMinute / 60)).padStart(2, '0')}:${String(d.gameMinute % 60).padStart(2, '0')}`
      + `  strokes ${d.from.track}/${d.from.lines} x${d.instances}, redraws ${prev ? d.redraws - prev.redraws : '?'} (${d.redraws} total)`
      + `, uploaded ${prev ? mb(d.upBytes - prev.upBytes) : '?'} MB (${mb(d.upBytes)} MB total), gpu ${d.gpuMs === null ? '?' : d.gpuMs.toFixed(1)} ms`
      + `  ${view(d)} parts: ${parts}`);
  }
  const resolve = flag('--dist') && scriptNames(flag('--dist'));
  const groups = new Map();
  for (const { at, detail: d } of slow) {
    for (const s of d.scripts) {
      const key = s.file && s.position >= 0 ? s.file + '@' + s.position : JSON.stringify([s.file, s.fn, s.invoker]);
      for (const doing of activity(d)) {
        if (!groups.has(doing)) groups.set(doing, new Map());
        const rows = groups.get(doing);
        if (!rows.has(key)) {
          const raw = `${s.file || '(inline)'}@${s.position} ${s.fn || s.invoker}`;
          rows.set(key, { name: resolve?.(s) || raw, ms: 0, count: 0, at });
        }
        const row = rows.get(key);
        row.ms += s.duration;
        row.count++;
      }
    }
  }
  for (const [doing, rows] of groups) {
    for (const by of ['ms', 'count']) {
      console.log(`  ${doing} by ${by}`);
      for (const r of [...rows.values()].sort((a, b) => b[by] - a[by]).slice(0, 10))
        console.log(`    ${r.ms.toFixed(1)} ms x${r.count}  first ${rel(r.at)}  ${r.name}`);
    }
  }
}

// passes
const passes = events.filter((e) => e.event === 'dm-pass').map((e) => {
  const d = e.detail, v = d.version;
  const at = (name) => find(new RegExp('^' + name + '$'), 0, (x) => x.detail.version === v)?.at;
  const stop = find(/^dm-stopped$/, 0, (x) => x.detail.version === v);
  return { ...d, estimate: at('dm-estimate'), early: at('dm-early-lines'), localEnd: at('dm-local-end'), localShown: at('dm-local-shown'), wholeStart: at('dm-whole-start'),
    held: at('dm-held'), final: at('dm-final'), stopped: stop?.at, ranMs: stop?.detail.ranMs };
});
const finals = events.filter((e) => e.event === 'dm-final');
const heldBy = (p) => {
  const q = passes.find((x) => x.version < p.version && x.held !== undefined && x.held <= p.sent && (x.final === undefined || x.final >= p.sent - 2000 || x.stopped >= p.sent - 2000));
  return q && p.sent - p.arrived > 2000 ? `; waited ${sec(p.sent - p.arrived)} behind pass ${q.version}'s ${q.final !== undefined ? 'final' : 'stop'}` : '';
};
const finalFor = (p) => finals.find((f) => f.detail.version >= p.version && f.at >= p.sent);

console.log('\nEDITS (seconds from the click; percent of the whole wait, click to calculating trips done)');
const clicks = events.filter((e) => e.source === 'page' && e.event === 'edit-click');
if (!clicks.length) console.log('  none recorded');
for (const [i, click] of clicks.entries()) {
  const op = click.detail.edit?.op, line = click.detail.edit?.line;
  const post = find(/^clock-post$/, click.at - 50);
  const answer = post && find(/^clock-answer$/, post.at, (x) => x.detail.seq === post.detail.seq);
  const applied = post && find(/^apply-end$/, post.at, (x) => x.detail.op === op);
  const next = clicks[i + 1]?.at ?? Infinity;
  const net = find(/^dm-network$/, click.at - 50);
  const pass = net?.detail.changed === false || (net && net.at - click.at > 20000) ? undefined : passes.find((p) => p.arrived >= (net?.at ?? click.at) - 50);
  const final = pass && finalFor(pass);
  const end = final?.at;
  const refused = answer?.detail.issues?.length;
  const head = `#${i + 1} ${op}${line !== undefined ? ' line ' + line : ''}  at ${rel(click.at)} into the session`;
  console.log(head + (pass && !refused && next < (end ?? Infinity) ? `   (edit #${i + 2} came ${sec(next - click.at)} later, before this one finished)` : ''));
  const ms = answer?.detail.ms;
  if (ms?.queued !== undefined) console.log('  ' + Object.entries(ms)
    .filter(([key]) => key === 'queued' || key.startsWith('behind:'))
    .map(([key, value]) => `${key} ${value.toFixed(1)} ms`).join('  '));
  if (refused) {
    console.log('  refused: ' + answer.detail.issues.join(', '));
    continue;
  }
  if (!pass) {
    const why = net && net.at - click.at > 20000 ? 'no network reached demand within 20 s (a change demand does not read, or its network came with a later edit)' : net?.detail.changed === false ? `its network reached demand ${sec(net.at - click.at)} later and changed nothing demand reads (no calculating)` : 'no demand pass followed (still waiting, or the recording ends first)';
    console.log('  ' + why);
    continue;
  }
  const total = end ? end - click.at : undefined;
  const pct = (a, b) => (total && a !== undefined && b !== undefined ? ` ${Math.round(((b - a) / total) * 100)}%` : '');
  const seg = (label, a, b) => (a !== undefined && b !== undefined ? `  ${label.padEnd(44)} ${((b - click.at) / 1000).toFixed(1).padStart(7)} s  (+${sec(b - a)}${pct(a, b)})` : `  ${label.padEnd(44)}       -`);
  if (post) console.log(`  clock: edit applied ${applied?.detail.ms !== undefined ? Math.round(applied.detail.ms) + ' ms' : '?'}, answered ${answer ? sec(answer.at - post.at) + ' after sent' : 'never seen'}`);
  let prev = click.at;
  const steps = [['network reached demand (clock, state, page)', pass.arrived], ['pass sent to the workers (queue / packs wait)', pass.sent],
    ['local stage ended', pass.localEnd], ['first lines shown', pass.localShown ?? pass.early], ['whole solve started', pass.wholeStart],
    pass.stopped ? ['pass stopped by a newer edit', pass.stopped] : null, ['calculating trips done' + (final && final.detail.version !== pass.version ? ` (pass ${final.detail.version})` : ''), end]].filter(Boolean);
  for (const [label, at] of steps) { console.log(seg(label, prev, at)); if (at !== undefined) prev = at; }
  console.log(`  pass ${pass.version}: ${pass.why}${pass.kind === 'edit' ? '' : ' (' + pass.kind + ')'}, ${pass.zones} zones, ${pass.markets} market packs${heldBy(pass)}`);
  const stop = end ?? Math.max(pass.sent + 1, ...[pass.localShown, pass.wholeStart, pass.stopped].filter(Boolean));
  const notable = events.filter((e) => e.at >= click.at && e.at <= stop && /^(dm-zone|dm-level|dm-worker-restart|dm-stopped|dm-held|dm-waiting|dm-market-packs)$/.test(e.event));
  for (const e of notable.slice(0, 40)) console.log('    ' + rel(e.at) + '  ' + e.event.slice(3) + ' ' + JSON.stringify(e.detail).slice(0, 150));
  if (notable.length > 40) console.log(`    ... ${notable.length - 40} more (--events)`);
  const settle = events.filter((e) => e.at >= click.at && e.at <= (end ?? stop) && /^settle/.test(e.event));
  for (const e of settle) console.log('    ' + rel(e.at) + '  ' + e.event + ' ' + JSON.stringify(e.detail));
}

console.log('\nPASSES  (arrived -> sent: waiting for packs, a final or a restart; local, shown, whole, final: seconds after sent)');
for (const p of passes) {
  const s = (v) => (v === undefined ? '    -' : ((v - p.sent) / 1000).toFixed(1).padStart(5));
  console.log(`  v${String(p.version).padEnd(4)} ${rel(p.sent)}  wait ${sec(p.sent - p.arrived).padStart(8)}  local ${s(p.localEnd)}  shown ${s(p.localShown)}  whole ${s(p.wholeStart)}  final ${s(p.final)}${p.stopped ? '  STOPPED after ' + sec(p.ranMs) : ''}  ${p.kind}, ${p.zones} zones: ${p.why}`);
}

console.log('\nCALCULATING TRIPS  (on / off)');
let on;
for (const e of events.filter((x) => x.event === 'dm-state')) {
  if (e.detail.calculating && on === undefined) on = e.at;
  else if (!e.detail.calculating && on !== undefined) { console.log(`  ${rel(on)} to ${rel(e.at)}  ${sec(e.at - on)}`); on = undefined; }
}
if (on !== undefined) console.log(`  ${rel(on)} to the end of the recording (still calculating)`);

const restarts = events.filter((e) => e.event === 'dm-worker-restart');
console.log('\nWORKER RESTARTS' + (restarts.length ? '' : '  none'));
for (const e of restarts) console.log(`  ${rel(e.at)}  worker ${e.detail.worker} ${e.detail.planned ? 'planned (memory)' : e.detail.download ? 'code download' : 'panic'}: ${e.detail.why}`);

const zones = events.filter((e) => e.event === 'dm-zone' && e.detail.ev === 'open');
console.log(`\nZONES  ${zones.length} opened (${zones.filter((e) => e.detail.bare).length} bare), ${events.filter((e) => e.event === 'dm-level').length} level changes, ${events.filter((e) => e.event === 'dm-zone' && e.detail.ev === 'closed').length} closed`);
// T-4585: each demand cache read (why it missed and, for a miss for want of any result for the network, what the slot's
// kept result was for and what differs; or when it showed) and each write (or why none was made); a read's later lines
// carry its fields again
const cache = events.filter((e) => e.event === 'dm-cache');
if (cache.length) {
  console.log('\nKEPT TRIPS (demand cache reads and writes)');
  for (const e of cache.slice(-20)) {
    const { t: _t, wrote, skip, missWhy, shown, ...d } = e.detail ?? {};
    const parts = [JSON.stringify(d)];
    if (shown) parts.push(`shown at ${rel(shown)}`);
    if (missWhy) parts.push('kept result: ' + JSON.stringify(missWhy).slice(0, 600));
    if (skip) parts.push('a write skipped: ' + skip);
    if (wrote) parts.push(`wrote at ${rel(wrote.t)}: ${wrote.ok ? 'ok' : 'FAILED'}, ${wrote.MB} MB${wrote.ahead ? ', with the load key (ahead)' : ''}`);
    console.log(`  ${rel(e.at)}  ${parts.join('; ')}`);
  }
}
// T-4585: networks that changed with no edit (what sent each, what in it changed); edits' are counted
const nets = events.filter((e) => e.event === 'dm-network' && e.detail?.changed);
const byEdit = nets.filter((e) => /^edit/.test(e.detail.why ?? 'edit'));
const other = nets.filter((e) => !byEdit.includes(e));
if (nets.some((e) => e.detail.why !== undefined)) {
  console.log(`\nNETWORK CHANGES WITH NO EDIT  (${other.length}; ${byEdit.length} more came with edits)`);
  for (const e of other.slice(-30)) console.log(`  ${rel(e.at)}  ${e.detail.why ?? '?'}${e.detail.diff ? '  ' + JSON.stringify(e.detail.diff).slice(0, 500) : ''}`);
}
const gaps = events.filter((e) => /heartbeat-gap|slow-phase|slow-receive|slow-query|page-error|clock-error|error/.test(e.event));
if (gaps.length) { console.log('\nSTALLS AND ERRORS'); for (const e of gaps.slice(-20)) console.log(`  ${rel(e.at)}  ${e.source} ${e.event} ${JSON.stringify(e.detail).slice(0, 160)}`); }
// T-4359: the load in hand (waitsFor: the solve it waits on, against the newest; packsIn: its packs all open) and what the
// status tag, the loading card and the zones' bars said, bars in tens of percent
const shownEv = events.filter((e) => e.event === 'dm-load' || e.event === 'dm-tag');
if (shownEv.length) {
  console.log('\nLOAD IN HAND AND WHAT THE TAG SAID' + (shownEv.length > 40 ? `  (last 40 of ${shownEv.length})` : ''));
  for (const e of shownEv.slice(-40)) {
    const { t: _t, ...d } = e.detail ?? {};
    console.log(`  ${rel(e.at)}  ${e.event === 'dm-load' ? 'load' : 'tag '}  ${JSON.stringify(d).slice(0, 220)}`);
  }
}
if (report.demandNow) {
  console.log(`\nAT DOWNLOAD  workers (WASM MB): ${(report.demandNow.workers ?? []).map((w) => w.wasm + '/' + w.need).join(' ')}  zones open ${report.demandNow.zonesOpen}, market packs ${report.demandNow.marketPacksOpen}`);
  if ('load' in report.demandNow) console.log(`  load in hand: ${JSON.stringify(report.demandNow.load)}\n  shown: ${JSON.stringify(report.demandNow.shown)}`);
}
if (args.includes('--events')) { console.log('\nALL EVENTS'); for (const e of events) console.log(`  ${rel(e.at)}  ${e.source} ${e.event} ${JSON.stringify(e.detail ?? '').slice(0, e.event.startsWith('frame-') ? undefined : 200)}`); }
