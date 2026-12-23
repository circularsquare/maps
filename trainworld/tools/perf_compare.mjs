// What a speed comparison of two builds must have alike, and what it may say (perf_bench.mjs compare runs it).
// How to run and read one: docs/orchestrator/publish.md "The full speed test".
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync } from 'node:fs';
import { basename, dirname, join, resolve } from 'node:path';
import { MAPS, r1, readDistIdentity } from './bench_gate.mjs';

// ---------------------------------------------------------------------------------------------- which build

const git = (...a) => {
  const r = spawnSync('git', ['-C', join(dirname(MAPS), 'website'), ...a], { encoding: 'utf8', windowsHide: true });
  if (r.status !== 0) throw new Error('git ' + a.join(' ') + ' in the website repository: ' + (r.stderr ?? r.error));
  return r.stdout;
};
const PAGES = ['trainsworld/index.html', 'trainsworld/beta/index.html'];
const escaped = (s) => s.replace(/[.]/g, '\\.');

/** the build and the data version a published page names */
const pageOf = (html) => ({ bundle: /assets\/(index-[^"'/]+\.js)/.exec(html)?.[1], data: /name="tw-data" content="[^"]*\/([^/"]+)\/"/.exec(html)?.[1] });

/** the page `version` was published with, from the website's history: its entry script (named by its content, so it
 * identifies the build) and the version of the data it read */
function publishedPage(version) {
  const names = new RegExp('(^|[^\\d.])' + escaped(version.slice(1)) + '(?!\\.?\\d)');
  const commit = git('log', '--format=%H %s', '--', ...PAGES).split('\n').find((l) => names.test(l.slice(41)))?.slice(0, 40);
  if (!commit) throw new Error(version + ' is not in the website\'s history: give the folder of its build');
  const page = git('show', '--name-only', '--format=', commit).split('\n').find((f) => PAGES.includes(f));
  return pageOf(git('show', commit + ':' + page));
}

const folders = (dir, rest = '') => (existsSync(dir) ? readdirSync(dir).map((d) => join(dir, d, rest)) : []).filter((d) => existsSync(join(d, 'index.html')));
/** every built game on this PC, the kept ones first */
const builds = () => [...folders(join(MAPS, 'artifacts/trainworld/publish'), 'dist'), ...folders(join(MAPS, 'artifacts/trainworld/perfbench/dist')),
  ...folders(join(MAPS, '.tw-trees'), 'trainworld/app/dist')];

/** One side: a release by its version (the very build players got) or any build's folder. A build is always timed on the
 * data in its own folder: another build's data can have other city numbers, and it then opens no intercity markets. */
export function findBuild(arg) {
  if (existsSync(join(arg, 'index.html'))) {
    const dist = resolve(arg);
    return { name: basename(dist) === 'dist' ? basename(dirname(dist)) : basename(dist), ...readDistIdentity(dist), published: null };
  }
  if (!/^v\d+(\.\d+)+$/.test(arg)) throw new Error(arg + ' is neither a build\'s folder nor a release such as v0.5.0.6');
  const page = publishedPage(arg);
  const dist = builds().find((d) => { try { return readDistIdentity(d).bundle === page.bundle; } catch { return false; } });
  if (!dist) throw new Error('the build published as ' + arg + ' (' + page.bundle + ', data ' + page.data + ') is not on this PC. Looked in artifacts/trainworld/publish, perfbench/dist and every tree\'s app/dist');
  return { name: arg, ...readDistIdentity(dist), published: page.data };
}

/** the live game as a side: opened at its own address, so it gets its map, data and markets the way a player's does */
export async function liveGame(url) {
  if (!/^https:\/\/anita\.garden\/trainsworld\/(beta\/)?$/.test(url)) throw new Error(url + ' is not the live game: https://anita.garden/trainsworld/ or https://anita.garden/trainsworld/beta/');
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' answered ' + r.status);
  const { bundle, data } = pageOf(await r.text());
  if (!bundle || !data) throw new Error(url + ' names no build or no data');
  const release = /v\d+(\.\d+)+/.exec(git('log', '-1', '--format=%s', '--', new URL(url).pathname.slice(1) + 'index.html'))?.[0];
  const name = release && publishedPage(release).bundle === bundle ? release + ' live' : 'the live game';
  return { name, dist: null, live: { url, bundle, data }, bundle, build: bundle, published: data };
}

/** where a side's data comes from, for the record */
export const dataOf = (side) => (side.live ? 'data ' + side.published + ', over the internet' : side.freeze ? 'data freeze ' + side.freeze : 'the data in its folder, with no record of which')
  + (side.published && !side.live ? '; published with data ' + side.published : '');

/** why compare can't run with these arguments, or null */
export function badOptions(args) {
  const gone = ['query', 'runs', 'edit-trips', 'no-ledger'].find((k) => args.includes('--' + k));
  if (gone) return `compare has no --${gone}: it opens both builds the way players get them (--pairs n sets how many pairs)`;
  if (args.includes('--first-open') && args.includes('--setup')) return '--setup compares the saves each build makes, and --first-open uses none: give one of them';
  return null;
}

// ---------------------------------------------------------------------------------------------- alike

/** What both sides must have alike, read from an opening (perf_bench's FACTS): name, reading, what to do. What the two
 * builds do with it (how many calculations, which worker gets a city) is the difference being timed, so it is shown instead. */
const ALIKE = [
  ['lines', (f) => f.lines, 'both must open the same network'],
  ['lines with trains', (f) => f.running, 'one build stops lines the other runs: use a save whose lines run in both'],
  ['cities opened', (f) => f.zones, 'one build\'s data has other cities: give it a folder holding the data it was made for'],
  ['intercity markets opened', (f) => f.markets, 'a build finds its markets only in data made for it: name the release (v0.4.7.4), or give a folder holding that data'],
  ['workers calculating trips', (f) => f.workers, 'Auto gives each build as many as its memory use allows, so set the number in both (--workers 2)'],
  ['page flags', (f) => f.flags, 'both must be opened with the same address'],
  ['graphics', (f) => f.graphics, 'both must draw with the same graphics driver'],
];

const equal = (x, y) => JSON.stringify(x) === JSON.stringify(y);
/** a reading in words; of a list its length, and what `other` lacks when the lengths are equal */
const shown = (x, other) => (!Array.isArray(x) ? x ?? 'not read'
  : x.length + (x.length === other?.length && !equal(x, other) ? ' (' + x.filter((id) => !other.includes(id)).join(', ') + ')' : ''));

/** what differs between the two sides' openings, a sentence each; empty when they may be timed against each other */
export function unlike(oldName, a, newName, b) {
  return ALIKE.filter(([, read]) => read(a) == null || !equal(read(a), read(b)))
    .map(([name, read, fix]) => `${name}: ${shown(read(a), read(b))} in ${oldName}, ${shown(read(b), read(a))} in ${newName}. To fix: ${fix}.`);
}

/** what is wrong with one opening by itself, also when both sides have it. `converts`: the save may be converted (--first-open, and
 * making a side's own save). No intercity market isn't here: a network far from other cities has none. */
export function faults(f, { converts = false } = {}) {
  return [
    f.converted && !converts && 'it converted the save while opening it',
    f.missing.length && 'files were missing: ' + f.missing.slice(0, 8).join(', ') + (f.missing.length > 8 ? ' and ' + (f.missing.length - 8) + ' more' : ''),
    f.unopened.length && 'it could not read some of its data and went on without: ' + f.unopened[0] + (f.unopened.length > 1 ? ' and ' + (f.unopened.length - 1) + ' more' : '') + '. To fix: give a folder whose data was made for this build',
    f.errors.length && 'the game reported an error: ' + f.errors[0],
    !f.zones?.length && 'it opened no city',
    !f.running && 'no line has trains',
    !f.workers && 'no worker calculates trips',
    (!f.graphics || f.graphics === 'none') && 'it has no graphics to draw the map with',
    !(f.drawn?.map > 0.5) && 'it drew no map',
    !f.drawn?.lines && 'it drew no lines',
  ].filter(Boolean);
}

/** how a timed opening differs from its own side's untimed one: such a run did other work and is timed again */
export function drift(first, f) {
  const same = [...ALIKE, ['workers sharing one city', (x) => x.shared]];
  return same.filter(([, read]) => !equal(read(first), read(f))).map(([name, read]) => `${name}: ${shown(read(f), read(first))} here, ${shown(read(first), read(f))} before timing`);
}

// ---------------------------------------------------------------------------------------------- the verdict

/** Each figure: place in a summary, unit, and `normal`: how far apart (%) one build was from itself in New York, on this PC
 * (largest gap in a pair, notes/T-7306.md) and on the laptop (highest minus lowest, the wider of notes/T-7507.md without its run
 * that dealt the city differently, which `drift` drops, and master's in notes/laptop-timing-2026-12-23.md). This PC has no figure
 * for trips after an edit: it takes the load's, the same kind of work. `waits`: files are waited for in it, so a live game's download is too. */
export const FIGURES = [
  { name: 'track shown', waits: true, at: 'wall.trackShown', unit: 's', normal: { pc: 62, laptop: 15 } },
  { name: 'lines shown', waits: true, at: 'wall.firstMap', unit: 's', normal: { pc: 44, laptop: 6 } },
  { name: 'trips calculated', waits: true, at: 'wall.trips', unit: 's', normal: { pc: 29, laptop: 3 } },
  { name: 'edit shows up', at: 'wall.editShows', unit: 's', normal: { pc: 27, laptop: 38 } },
  { name: 'trips calculated after the edit', at: 'wall.editTrips', unit: 's', normal: { pc: 29, laptop: 47 } },
  { name: 'processor time, load', at: 'cpu.load', unit: 's', normal: { pc: 10, laptop: 3 } },
  { name: 'highest memory', at: 'mem.tabPeak', unit: 'MB', normal: { pc: 5.2, laptop: 8 } },
  { name: 'settled memory', at: 'mem.settled.total', unit: 'MB', normal: { pc: 2.3, laptop: 2 } },
];
const STEP = { s: 0.1, MB: 1 };   // what a summary rounds to: two readings one step apart are equal
const read = (o, at) => at.split('.').reduce((x, k) => x?.[k], o);

/** One figure over the pairs (`base[i]` and `head[i]` ran next to each other). Slower or faster only when the average pair
 * differs by more than one build differs from itself and no run of one build reaches the other's. */
export function judge(base, head, { at, unit, normal }, machine) {
  const pairs = base.map((b, i) => [read(b, at), read(head[i], at)]);
  if (!pairs.length || pairs.flat().some((x) => typeof x !== 'number' || !(x > 0))) return { say: 'not comparable', change: null };
  const [b, h] = [pairs.map((p) => p[0]), pairs.map((p) => p[1])], mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
  const change = mean(pairs.map(([x, y]) => 100 * (y / x - 1))), range = normal[machine];
  const apart = Math.min(...h) > Math.max(...b) || Math.max(...h) < Math.min(...b);
  const more = change > 0;
  const say = Math.abs(mean(h) - mean(b)) <= STEP[unit] * 1.001 ? 'same'
    : Math.abs(change) > range ? (apart ? (unit === 's' ? (more ? 'slower' : 'faster') : more ? 'more' : 'less') : 'can\'t tell')
      : apart && pairs.length > 2 && Math.abs(change) > range / 2 ? 'can\'t tell' : 'same';
  return { say, change, range, base: b, head: h, gap: Math.max(...pairs.map(([x, y]) => Math.abs(100 * (y / x - 1)))) };
}

const signed = (x) => (x > 0 ? '+' : '') + r1(x, Math.abs(x) < 10 ? 1 : 0) + '%';
const table = (head, rows) => [head, head.map(() => '---'), ...rows].map((r) => '| ' + r.join(' | ') + ' |').join('\n');
const AS_PLAYED = 'This compares code and data together, as a player gets them, not the code alone.';

/** seconds from a load's last city file to its trips, a run each */
const afterFiles = (runs) => runs.map((r) => (r.filesIn == null || r.wall.trips == null ? '?' : r1(r.wall.trips - r.filesIn))).join(', ') + ' s';
/** the result for Anita: a sentence, then every run of every figure. `unfair`: what spoiled the timing; then no figure gets a verdict.
 * `live`: the names of the sides that download over the internet; with any, the figures that wait for files get none */
export function report({ title, oldName, newName, base, head, machine, notes = [], unfair = null, live = [] }) {
  const rows = FIGURES.map((f) => ({ ...f, ...judge(base, head, f, machine), ...(unfair ? { say: 'not fair' } : live.length && f.waits ? { say: 'not fair: downloads' } : {}) }));
  const list = (...says) => rows.filter((r) => says.includes(r.say)).map((r) => r.name + (r.say === 'same' || r.say.startsWith('not fair') || r.change === null ? '' : ' ' + signed(r.change))).join(', ');
  const unclear = list('can\'t tell');
  if (live.length) notes = [(live.length > 1 ? 'Both sides download their files over the internet' : live[0] + ' downloads its files over the internet and the other side reads them from this computer')
    + `, so ${FIGURES.filter((f) => f.waits).map((f) => '"' + f.name + '"').join(', ')} get no verdict. Processor time, memory and the edit's figures are fair.`, ...notes];
  return [title, AS_PLAYED, ...(unfair ? ['NOT FAIR, so no verdict: ' + unfair + '. Run it again.'] : []), '',
    ...[['Slower or more', list('slower', 'more')], ['Faster or less', list('faster', 'less')], ['The same, within the normal range', list('same')],
      ['Can\'t tell', unclear && unclear + '. More pairs may settle it (--pairs 6)'], ['Not comparable, no reading in one build', list('not comparable')]].filter(([, x]) => x).map(([k, x]) => k + ': ' + x + '.'), '',
    table(['', oldName + ' (old)', newName + ' (new)', 'new against old', 'normal range', 'verdict'],
      rows.map((r) => (r.change === null ? [r.name, '-', '-', '-', '-', r.say]
        : [r.name, r.base.join(', ') + ' ' + r.unit, r.head.join(', ') + ' ' + r.unit, r.say.startsWith('not fair') ? '-' : signed(r.change), 'up to ' + r.range + '%', r.say])).concat(live.length ? [['trips calculated, after the last city file', afterFiles(base), afterFiles(head), '-', '-', 'no verdict']] : [])), '',
    ...notes].join('\n');
}

/** the same table for a pair that must not be timed: a reason in every row, no number */
export function refusal(title, why) {
  return ['NOT TIMED: ' + title, ...why.map((w) => '- ' + w), '', table(['', 'verdict'], FIGURES.map((f) => [f.name, 'not comparable: ' + why[0].split('. To fix:')[0]]))].join('\n');
}

/** what each build did with the same network, in words: part of the difference, never a reason to stop */
export const workDone = (name, runs) => `${name}: ${[...new Set(runs.map((r) => r.work.solves))].join(' or ')} calculation(s) at the load, `
  + `${runs[0].facts.workers} workers${runs[0].facts.shared ? ', at most ' + runs[0].facts.shared + ' on one city' : ''}, ${runs[0].facts.trains} trains, ${runs[0].work.railTripsPerDay} rail trips a day.`;
