// T-3556: the harness's action layer: what a player does, as plain calls on lon/lat points and visible
// labels, through a small driver (lib/play.mjs is the Playwright one). Nothing here imports Playwright, so
// a later surface (an in-page API, an MCP-style wrapper for outside agents) can put its own driver under
// the same calls. Arguments and results are JSON: [lng, lat] points, labels and text as shown.
//
// The driver:
//   input                         'mouse' or 'touch'
//   see(name, arg) / state(name, arg)   a read from lib/reads.mjs, run in the page
//   move(x, y, { steps })         pointer to page px
//   press(x, y, { shift, ctrl, double })  a click (mouse) at page px
//   tap(x, y)                     a finger's tap at page px
//   control(target, how)          press a control: target { name, role = 'button', within, exact = true, nth, css };
//                                 how { file } answers the file picker it opens
//   fill(target, text)            type into a field (or a typed value's button) and press Enter
//   key(combo), text(s)           keyboard
//   camera({ center, zoom, bearing, pitch })   the view (a player's pan and zoom, done in one step)
//   sleep(ms)

/** @typedef {[number, number]} LngLat */

const PRESS_SETTLE_MS = 120;

/** One row from `lines` or `stations` by number (or digits-only text), exact name, selection, or sole row. */
function pickOne(rows, which, kind, selected) {
  const num = (r) => r.num ?? r.id;
  const show = (xs) => xs.slice(0, 10).map((r) => `${num(r)} "${r.name}"`).join(', ') + (xs.length > 10 ? ` (+${xs.length - 10} more)` : '');
  const target = which ?? (selected?.kind === kind ? selected[kind] : null);
  if (target === null || target === undefined) {
    if (rows.length === 1) return rows[0];
    throw new Error(`no ${kind} given and none selected; ${kind}s: ${rows.length ? show(rows) : 'none'}`);
  }
  const byNum = typeof target === 'number' || (typeof target === 'string' && /^\d+$/.test(target));
  const matches = byNum ? rows.filter((r) => num(r) === Number(target)) : rows.filter((r) => r.name === target);
  if (matches.length === 1) return matches[0];
  if (!matches.length) throw new Error(`no ${kind} ${JSON.stringify(target)}; ${kind}s: ${rows.length ? show(rows) : 'none'}`);
  throw new Error(`${matches.length} ${kind}s ${byNum ? 'with number' : 'named'} ${JSON.stringify(target)}: ${show(matches)}`);
}

/** poll `get` until `ok(value)`; the last value, or throws naming `what` after `timeout` ms */
async function until(d, get, ok, { timeout = 30000, every = 150, what = 'a condition' } = {}) {
  const t0 = Date.now();
  let v;
  for (;;) {
    v = await get();
    if (ok(v)) return v;
    if (Date.now() - t0 > timeout) throw new Error(`timed out after ${timeout} ms waiting for ${what}: ${JSON.stringify(v)?.slice(0, 300)}`);
    await d.sleep(every);
  }
}

const TRACK_TYPES = { regular: 'Regular', hsr: 'High speed', tram: 'Tram', monorail: 'Monorail', rubberTyred: 'Rubber-tired metro', maglev: 'Maglev', cable: 'Cable car', busway: 'Busway' };
const TRACK_COUNTS = { 1: 'Single track', 2: 'Double track', 4: '4 tracks' };
const SNAPS = { streets: 'Snap to streets', real: 'Snap to real world network', roads: 'Snap to roads', beside: 'Snap beside track' };
const TOOL_LABELS = { track: 'Track', station: 'Station', delete: 'Delete', select: 'Select' };
const STATION_KINDS = { auto: 'Auto', rail: 'Train station', tram: 'Tram stop', monorail: 'Monorail station', rubberTyred: 'Rubber-tired metro station', maglev: 'Maglev station', cable: 'Cable car station', bus: 'Bus station', port: 'Port' };
const STATION_TEMPLATES = { side: 'Side platforms', island: 'Island platform', single: 'Single platform', outer: 'Side platforms on outer tracks', draw: 'Draw platform' };
const SELECT_MODES = { blueprint: 'Blueprints or track', track: 'Track only', demand: 'Demand' };
const DELETE_MODES = { all: 'All tracks', one: 'One track' };
const TABS = { build: 'Build', lines: 'Lines', stations: 'Stations', money: 'Finances', cities: 'Cities', settings: 'Settings', saves: 'Saved games' };
const levelName = (l) => `Level ${l > 0 ? '+' + l : l < 0 ? '−' + -l : '0'}`;

/**
 * Place a station through the edit API the station tool's way (a new anchor node, never reusing a
 * joint node id) and return its new station number from the edit answer's `stations` (`last_stations()`):
 * `{ ok: true, station }` or `{ ok: false, issues }`.
 */
export async function placeStationEdit(page, { at, platform = 200, name = '' }) {
  return page.evaluate(async ({ at, platform, name }) => {
    const r = await window.tw.client.edit({ op: 'addStation', at, platform, name });
    if (!r?.ok) return { ok: false, issues: r?.issues ?? [] };
    if (r.stations?.length !== 1) return { ok: false, issues: [`ExpectedOneStation:${r.stations?.length ?? 0}`] };
    return { ok: true, station: r.stations[0] };
  }, { at, platform, name });
}

/** What is blueprint now: track edge ids and station numbers, as the `construct` edit takes them. */
export const blueprints = (page) => page.evaluate(() => {
  const w = window.tw.world.value;
  return { edges: w.edges.filter((e) => e.built === false).map((e) => e.id), stations: w.save.stations.filter((s) => s.built === false).map((s) => s.num) };
});

/** An edit sent in the page, waiting for the world to take it: `{ line, refused }`, `refused` empty only on `ok: true`.
 * `editNote`: through world.edit, which records the player's edits. */
async function sendEdit(page, step, op, editNote) {
  const a = await page.evaluate(async ([op, editNote]) => {
    const tw = window.tw, c = editNote ? await import('/src/game/world.ts') : tw.client;
    const w0 = tw.world.value, t = performance.now();
    const a = await c.edit(op);
    while (a?.ok === true && tw.world.value === w0 && performance.now() - t < 3000) await new Promise((r) => setTimeout(r, 30));
    return { ok: a?.ok, issues: a?.issues, line: a?.line };
  }, [op, editNote]);
  const refused = a.ok === true ? [] : a.issues?.length ? a.issues.map((i) => `${step}: ${i}`) : [`${step}: refused`];
  return { line: a.line, refused };
}

/** One Construct of what was drawn since `before` (`blueprints`), a new line's crossovers with it, as a player presses
 * it once. Answers [] when all of it is built and `line` is running, else why not. */
async function constructDrawn(page, before, line, editNote) {
  const drawn = async () => {
    const now = await blueprints(page);
    return { edges: now.edges.filter((id) => !before.edges.includes(id)), stations: now.stations.filter((n) => !before.stations.includes(n)) };
  };
  const { refused } = await sendEdit(page, 'construct', { op: 'construct', ...await drawn() }, editNote);
  if (refused.length) return refused;
  const left = await drawn();
  const names = [...left.edges.map((id) => `track ${id}`), ...left.stations.map((n) => `station ${n}`)];
  if (names.length) return [`still blueprint after Construct: ${names.join(', ')}`];
  const why = await page.evaluate(async (line) => {
    const tw = window.tw, t = performance.now();
    const found = () => tw.world.value.save.lines.find((l) => Number(l.id) === line);
    const stats = () => tw.world.value.lineStats[found()?.id];
    // `owed`: its trains are still being worked out
    while (stats()?.status === 'owed' && performance.now() - t < 10000) await new Promise((r) => setTimeout(r, 30));
    if (!found()) return `line ${line} is not in the save`;
    const s = stats();
    return s?.status === 'running' ? null : `line ${found().name} is not running: ${s?.status}${s?.issue ? ` (${s.issue})` : ''}`;
  }, line);
  return why ? [why] : [];
}

/**
 * The end of a test line's edit, on stations drawn since `before` (`blueprints`): the line, its `trains`
 * ([high, medium, low], null for none), then `constructDrawn`. `{ line, refused }`: `line` null when none was added.
 */
export async function lineDrawn(page, before, { stops, name, colour = '#0a7d3b', trains = null, editNote = false }) {
  const added = await sendEdit(page, 'line', { op: 'addLine', stops, name, colour }, editNote);
  if (added.refused.length) return { line: null, refused: added.refused };
  const counted = trains ? (await sendEdit(page, 'trains', { op: 'setTrainCount', line: added.line, trains }, editNote)).refused : [];
  return { line: added.line ?? null, refused: [...counted, ...await constructDrawn(page, before, added.line, editNote)] };
}

/**
 * The calls on a game through driver `d`: `act` (player input), `see` (what the screen shows), `state` (named
 * game-state reads for asserts, never for outside agents), `toScreen`/`toLngLat` (exact, the map's projection).
 */
export function actions(d) {
  const see = (name, arg) => d.see(name, arg);
  const state = (name, arg) => d.state(name, arg);

  const isAim = (p) => !!p && typeof p === 'object' && !Array.isArray(p) && p.edge !== undefined;
  const placement = (p) => isAim(p) && p.frac != null && p.exact == null ? { ...p, exact: true } : p;

  function reportMove(pt, why) {
    if (!pt?.moved) return;
    const { from, cover } = pt.moved;
    const line = `${why} moved ${pt.metres} m on piece ${pt.edge} from ${from} to ${+pt.frac.toFixed(9)} (${cover})`;
    (d.onAimMove ?? console.error)(line);
  }

  async function project(p) {
    if (Array.isArray(p)) {
      const [screen] = await state('toScreen', [p]);
      return { lngLat: p, screen };
    }
    if (!isAim(p)) throw new Error(`expected [lng, lat] or { edge, slot?, frac?, exact? }, got ${JSON.stringify(p)}`);
    const pt = await state('trackPoint', p);
    if (!pt) throw new Error(`no drawn track for ${JSON.stringify(p)}`);
    return pt;
  }

  function mean(points) {
    return [0, 1].map(i => points.reduce((sum, p) => sum + p[i], 0) / points.length);
  }

  // A pan invalidates every pixel in a gesture, including the start of a drag.
  async function aimAt(points, center) {
    const read = () => Promise.all(points.map(project));
    const targets = await read();
    if (targets.every(t => t.screen.onMap)) return targets;
    await act.camera(center ?? mean(targets.map(t => t.lngLat)));
    return read();
  }

  // Camera centring needs the requested geography even when it isn't clickable yet.
  async function zoomTo(p, zoom) {
    await act.camera(Array.isArray(p) ? p : (await project({ ...p, exact: true })).lngLat, zoom);
  }

  function resolved(target, p) {
    if (target && p?.exact) reachable(target, p, 'aim');
    else reportMove(target, 'trackPoint');
    return target;
  }

  async function resolvePoint(p) {
    if (Array.isArray(p)) return p;
    const [target] = await aimAt([p]);
    return resolved(target, p).lngLat;
  }

  /** page px of a point, refusing one a press would not reach the map at (for an aim hint, would not hit its track) */
  function reachable(target, p, why) {
    const { lngLat, screen: s } = target;
    if (!s.onMap) {
      const where = isAim(p) ? `on ${JSON.stringify(p)}` : `at [${lngLat}]`;
      throw new Error(`can't ${why} ${where}: ${s.cover} is there (page px ${Math.round(s.x)}, ${Math.round(s.y)}); move the camera or close the panel`);
    }
    reportMove(target, why);
    return { ...s, lngLat };
  }

  async function at(p, why = 'press', center) {
    const [target] = await aimAt([p], center);
    return reachable(target, p, why);
  }

  /** a press at a lon/lat: a click with the mouse, a tap with a finger */
  async function pressAt(p, { shift = false, ctrl = false, double = false, button = 'left' } = {}) {
    const s = await at(p);
    if (d.input === 'touch') await d.tap(s.x, s.y);
    else {
      await d.move(s.x, s.y, { steps: 4 });
      await d.press(s.x, s.y, { shift, ctrl, double, button });
    }
    await d.sleep(PRESS_SETTLE_MS);
    return s;
  }

  async function mapIdle(timeout = 60000) {
    await until(d, () => state('mapIdle'), Boolean, { timeout, what: 'the map to stop moving' }).catch(() => {});
  }

  /** set a toolbar switch (by its name) to `on`, pressing it only when it differs */
  async function setSwitch(name, on) {
    const tb = await see('toolbar');
    if (!(name in tb.pressed)) {
      if (on === false && Object.values(SNAPS).includes(name)) return;
      throw new Error(`no switch "${name}" on the ${tb.bar || 'tool'} bar; it has ${Object.keys(tb.pressed).join(', ')}`);
    }
    if (tb.pressed[name] !== on) await d.control({ name, within: '.tool-bar' });
    const now = await see('toolbar');
    if (now.pressed[name] !== on) throw new Error(`the "${name}" switch would not turn ${on ? 'on' : 'off'}`);
  }

  /** step a numeric stepper in `within` until its value parses to `want` */
  async function stepTo(label, want, { within = '.tool-bar', count = true, maxSteps = 20 } = {}) {
    const fewer = `${count ? 'Fewer' : 'Less'} ${label}`, more = `More ${label}`;
    for (let i = 0; i < maxSteps; i++) {
      const tb = await see('toolbar');
      const cur = parseInt(tb.steppers?.[label] ?? '', 10);
      if (cur === want) return cur;
      if (!Number.isFinite(cur)) throw new Error(`stepper "${label}" not found on ${within}; have ${JSON.stringify(tb.steppers)}`);
      await d.control({ name: cur < want ? more : fewer, within });
      await d.sleep(40);
    }
    throw new Error(`stepper "${label}" did not reach ${want}`);
  }

  const act = {
    /** move the camera to `center` [lng, lat] at `zoom`, then wait for the map to settle */
    async camera(center, zoom, { bearing, pitch } = {}) {
      await d.camera({ center, zoom, bearing, pitch });
      await mapIdle();
    },

    /** open a dock tab by name: build, lines, stations, money, cities, settings (or its label) */
    async tab(name) {
      await d.control({ name: TABS[name] ?? name, within: '#dock nav.tabs' });
    },

    /**
     * Pick a build tool (track, station, delete, select) in the Build tab and set its bar's options, each
     * pressed only when it differs:
     * - track: `type` (regular, hsr, tram, busway), `tracks` (1..16), `level` (-3..3; -5..5 with Settings),
     *   `spacing` (m), `targetSpeed`, `flyoverSpeed`, `advanced`, `snap` ({ streets, real, roads, beside }),
     *   `keepPlacing`, `ramp`, `reach`
     * - station: `kind` (auto, rail, tram, bus, port), `template` (side, island, single, draw; or `oneTrack`),
     *   `tracks` (2..16 when wideTrack), `lengthSteps` (+/- steps on station length)
     * - select: `mode` (blueprint, track, demand)
     * - delete: `mode` (all, one)
     */
    async tool(name, opts = {}) {
      const label = TOOL_LABELS[name] ?? name;
      if ((await see('toolbar')).tool !== label) {
        await act.tab('build');
        await d.control({ css: `.tool-pick button:has(.tool-label:text-is("${label}"))` });
      }
      if (name === 'track') {
        if (opts.type) {
          const want = TRACK_TYPES[opts.type] ?? opts.type;
          if ((await see('toolbar')).type !== want) await d.control({ name: want, within: '.track-bar' });
        }
        if (opts.level !== undefined) await setSwitch(levelName(opts.level), true);
        const switches = [
          ['Ramp over track you cross', opts.ramp],
          ['Keep placing track', opts.keepPlacing],
          ['Track reach', opts.reach],
        ].filter(([, on]) => on !== undefined);
        const advanced = opts.advanced ?? (switches.length ? (await see('toolbar')).advanced : undefined);
        const toggleAdvanced = () => d.control({ css: '.track-bar button.tb-advanced' });
        let customCount;
        if (opts.tracks !== undefined) {
          const n = Number(opts.tracks);
          if (n === 1 || n === 2) await setSwitch(TRACK_COUNTS[n], true);
          else if (n >= 3 && n <= 16) {
            const tb = await see('toolbar');
            if (tb.moreTracks === n && `${n} tracks` in tb.pressed) {
              await setSwitch(`${n} tracks`, true);
            } else {
              customCount = n;
            }
          } else throw new Error(`tracks wants 1..16, got ${opts.tracks}`);
        }
        const needAdv = customCount || switches.length || opts.spacing !== undefined || opts.targetSpeed !== undefined || opts.flyoverSpeed !== undefined;
        if (needAdv && !(await see('toolbar')).advanced) await toggleAdvanced();
        if (customCount) await stepTo('tracks', customCount, { within: '.track-bar', count: true });
        if (opts.spacing !== undefined) await d.fill({ name: 'Type track spacing', within: '.track-bar', exact: false }, String(opts.spacing));
        if (opts.targetSpeed !== undefined) await d.fill({ name: 'Type target max speed', within: '.track-bar', exact: false }, String(opts.targetSpeed));
        if (opts.flyoverSpeed !== undefined) await d.fill({ name: 'Type flyover speed', within: '.track-bar', exact: false }, String(opts.flyoverSpeed));
        for (const [label, on] of switches) await setSwitch(label, on);
        if (advanced !== undefined && (await see('toolbar')).advanced !== !!advanced) await toggleAdvanced();
        for (const [k, on] of Object.entries(opts.snap ?? {})) await setSwitch(SNAPS[k] ?? k, on);
      }
      if (name === 'station') {
        if (opts.kind) await setSwitch(STATION_KINDS[opts.kind] ?? opts.kind, true);
        // T-3963: the station bar's templates (`oneTrack`: Single platform or Side platforms, as before)
        const template = opts.template ?? (opts.oneTrack === undefined ? undefined : opts.oneTrack ? 'single' : 'side');
        if (template) await setSwitch(STATION_TEMPLATES[template] ?? template, true);
        if (opts.tracks !== undefined) await stepTo(template === 'outer' ? 'tracks the station covers' : 'platforms the station covers', Number(opts.tracks), { within: '.station-bar', count: true });
        if (opts.lengthSteps) {
          const btn = opts.lengthSteps > 0 ? 'More station length' : 'Less station length';
          for (let i = 0; i < Math.abs(opts.lengthSteps); i++) { await d.control({ name: btn, within: '.station-bar' }); await d.sleep(40); }
        }
      }
      if (name === 'select' && opts.mode) await setSwitch(SELECT_MODES[opts.mode] ?? opts.mode, true);
      if (name === 'delete' && opts.mode) await setSwitch(DELETE_MODES[opts.mode] ?? opts.mode, true);
      return see('toolbar');
    },

    /**
     * Draw track through `points` [[lng, lat], ...] with the track tool as it is set (call `tool` first): a
     * press at the first point, then at each next one once its ghost has landed, Shift held to carry the run on.
     * Per segment: whether it was placed, the edges it added, the ghost's length and cost, and the notice shown.
     * `before(i)`, when given, runs with the pointer resting on point i just before its press (a check's own probe
     * of the hover or the ghost); `settleMs` is the rest after the ghost lands.
     */
    async drawTrack(points, { settleMs = 400, timeout = 30000, before: probe = null } = {}) {
      const { tool, bar } = await see('toolbar');
      if (tool !== 'Track' && bar !== 'Track') throw new Error('drawTrack wants the track tool in hand: act.tool("track", ...) first');
      if (points.length < 2) throw new Error('drawTrack wants two points or more');
      const segments = [];
      const center = points.every(Array.isArray) ? mean(points) : undefined;
      const s0 = await at(points[0], 'press', center);
      if (d.input === 'touch') await d.tap(s0.x, s0.y);
      else {
        await d.move(s0.x, s0.y, { steps: 3 });
        if (probe) { await d.sleep(500); await probe(0); }
        await d.press(s0.x, s0.y);
      }
      await d.sleep(PRESS_SETTLE_MS);
      for (let i = 1; i < points.length; i++) {
        const s = await at(points[i], 'press', center);
        const before = await state('edgeIds');
        if (d.input === 'touch') await d.tap(s.x, s.y);
        else await d.move(s.x, s.y, { steps: 8 });
        const ghost = await until(d, () => state('drawing'), (g) => g.settled && !['search', 'fit', 'preview'].includes(g.street) && !['rest', 'search', 'fit', 'preview'].includes(g.real), { timeout, what: 'the ghost' }).catch((e) => ({ error: e.message }));
        await d.sleep(settleMs);
        const g = await state('drawing');
        if (probe) await probe(i);
        const last = i === points.length - 1;
        if (d.input === 'touch') await d.tap(s.x, s.y); // the second tap on the same spot confirms
        else await d.press(s.x, s.y, { shift: !last });
        const edges = await until(d, async () => (await state('drawing')).placing ? [] : state('edgesFrom', { before }),
          (added) => added.length > 0, { timeout, what: 'the segment to be placed' }).catch(() => []);
        segments.push({ ok: edges.length > 0, edges, ghost: g.preview ?? ghost.preview ?? null, notes: await see('notes') });
        if (!edges.length) break;
      }
      // a run left open ends: Enter with a keyboard, the touch bar's stop button (its cross) with a finger
      if ((await state('drawing')).start) await (d.input === 'touch' ? d.control({ css: '.touch-bar-host button.stop' }) : d.key('Enter'));
      return { ok: segments.length === points.length - 1 && segments.every((s) => s.ok), segments };
    },

    /** the Build tab's Construct blueprints; waits until no piece is left unbuilt */
    async construct({ timeout = 60000 } = {}) {
      await act.tab('build');
      await d.control({ name: 'Construct blueprints', exact: false, within: '#dock' });
      await until(d, () => state('edgesFrom', { from: 0 }), (es) => es.every((e) => e.built !== false), { timeout, what: 'construction' });
    },

    /** place a station with the station tool (as set) at `p`; the new station, or { ok: false, notes } */
    async placeStation(p, { timeout = 15000 } = {}) {
      if ((await see('toolbar')).tool !== 'Station') await act.tool('station');
      const before = await state('counts');
      const point = placement(p);
      let hit = await pressAt(point);
      if (d.input === 'touch') hit = await pressAt(point);
      const ok = await until(d, () => state('counts'), (c) => c.stations > before.stations, { timeout, what: 'the station' }).then(() => true, () => false);
      if (!ok) return { ok: false, notes: await see('notes') };
      const [s] = await state('stations', { near: hit.lngLat, limit: 1 });
      return { ok: true, ...s };
    },

    /**
     * A new line from the Lines tab's New line button: named `name` in the field it opens (the default kept
     * when none), each of `stops` ([lng, lat] each, pressed at the nearest station's own point) added, then Done.
     * Zoomed out the map draws no stations to press: `zoom` moves the camera to each stop at that zoom first.
     * The line { num, id, name, stops } as the world holds it.
     */
    async newLine(stops, { name = null, zoom = null, timeout = 8000 } = {}) {
      const before = await state('lines');
      await act.tab('lines');
      await d.control({ name: 'New line', within: '#dock .pane' });
      const made = await until(d, () => state('lines'), (ls) => ls.length > before.length, { timeout, what: 'the new line' });
      const line = made.find((l) => !before.some((b) => b.id === l.id));
      // the name field opens focused; Enter keeps what is in it
      await d.sleep(300);
      if (name !== null) await d.fill({ focused: true }, name);
      else await d.key('Enter');
      for (const [k, p] of stops.entries()) {
        const [s] = await state('stations', { near: p, limit: 1 });
        if (!s) throw new Error('no station to add as a stop');
        if (zoom !== null) await act.camera([s.lng, s.lat], zoom);
        await pressAt([s.lng, s.lat]);
        await until(d, () => state('lines'), (ls) => ls.find((l) => l.id === line.id)?.stops.length > k, { timeout, what: `stop ${k + 1} (${s.name})` })
          .catch(async () => { throw new Error(`stop ${k + 1} (${s.name}) was not added; the tool says: ${(await see('notes')).map((n) => n.text).join(' / ')} (zoomed out, no station is drawn to press: pass { zoom: 15 })`); });
      }
      await d.control({ name: 'Done', within: '#tool-notes' });
      return (await state('lines')).find((l) => l.id === line.id);
    },

    /** select what is at `p` with the select tool (a station, a line, a train) and return the panel */
    async selectAt(p) {
      if ((await see('toolbar')).tool) await d.key('Escape');
      await pressAt(p);
      await d.sleep(400);
      return see('panel');
    },

    /** open a line's panel from the Lines tab by its name (or `id` when several lines may share a name).
     * Filters by name first so lines past the list's initial row batch (ROWS_FIRST) are rendered, then restores
     * the filter. T-4294: the list sorts by riders and keeps its row elements in place when it sorts again, so
     * while trips are calculated the row found can hold another line by the press: pressed again until the open
     * line matches (`again` on the panel read: the presses that opened another). */
    async openLine(name, { id = null, world = false } = {}) {
      await act.tab('lines');
      if (world) await d.control({ css: '#dock .line-list-actions .scope button:last-child' });
      const filter = await see('listFilter');
      const findBtn = { name: 'Filter by name', within: '#dock .line-list-actions' };
      const findInput = { css: '#dock .pane .list-find input' };
      const filtered = !!filter?.has;
      if (filtered) {
        if (!filter.open) await d.control(findBtn);
        await d.fill(findInput, name);
      }
      const row = id ? `#dock .pane li[data-drop="l:${id}"]` : `#dock .pane li:has(.line-name[data-tip=${JSON.stringify(name)}])`;
      try {
        for (let k = 0; k < 3; k++) {
          await d.control({ css: row });
          const ok = id
            ? await until(d, () => state('selection'), (s) => s?.kind === 'line' && s.line === id, { timeout: 3000, what: `line ${id} (${name})` }).catch(() => null)
            : await until(d, () => see('panel'), (x) => x?.title === name, { timeout: 3000, what: `the panel of ${name}` }).catch(() => null);
          if (ok) {
            const p = id ? await see('panel') : ok;
            return k ? { ...p, again: k } : p;
          }
        }
        throw new Error(`pressed the row of ${name} three times; the panel open is ${JSON.stringify((await see('panel'))?.title ?? null)}`);
      } finally {
        if (filtered) {
          if (!filter.open) await d.control(findBtn).catch(() => {});
          else if (filter.text) await d.fill(findInput, filter.text).catch(() => {});
          else { await d.control(findInput).catch(() => {}); await d.key('Escape').catch(() => {}); }
        }
      }
    },

    /** the open line panel's trains by demand level, typed into each row's value: [high, medium, low] (null leaves one) */
    async setTrains(levels) {
      for (const [i, n] of levels.entries()) if (n !== null && n !== undefined) await d.fill({ name: 'Type trains on the line', within: '#inspector', exact: false, nth: i }, String(n));
      await d.sleep(800);
      return see('line');
    },

    /** press a control by its visible name (or aria-label), within a part of the page (a CSS selector) */
    click: (name, { within, role = 'button', exact = true, nth, shift = false, ctrl = false } = {}) => d.control({ name, within, role, exact, nth }, { shift, ctrl }),
    /** type `text` into a field by its label (or a typed value's button) and press Enter */
    type: (name, text, { within, exact = false, nth } = {}) => d.fill({ name, within, exact, nth }, text),
    /** a key or chord, e.g. 'Enter', 'Escape', 'Control+Z' */
    key: (combo) => d.key(combo),
    /** a press at a lon/lat (or { edge, slot?, frac? }), a click or a tap; `shift`, `ctrl`, `double`, `button` for the mouse */
    press: pressAt,

    /** T-5151: hover the pointer at `p` ([lng, lat] or { edge, slot?, frac? }) and return snap target + visible feedback */
    async hover(p, { steps = 6, settleMs = 150 } = {}) {
      const s = await at(p, 'hover');
      await d.move(s.x, s.y, { steps });
      if (settleMs > 0) await d.sleep(settleMs);
      return { lngLat: s.lngLat, snap: await state('snapAt', s.lngLat), feedback: await see('feedback') };
    },

    /** T-5151: drag the pointer on the map from `from` to `to` (each [lng, lat] or { edge, slot?, frac? }) */
    async drag(from, to, { steps = 12, shift = false, ctrl = false, holdMs = 100 } = {}) {
      const b0 = await state('bonks');
      const [start, end] = await aimAt([from, to]);
      const s0 = reachable(start, from, 'drag start');
      const s1 = reachable(end, to, 'drag end');
      await d.drag(s0.x, s0.y, s1.x, s1.y, { steps, shift, ctrl, holdMs });
      await d.sleep(PRESS_SETTLE_MS);
      return {
        from: s0.lngLat, to: s1.lngLat,
        movePlan: await state('movePlan'),
        feedback: await see('feedback'),
        bonks: await state('bonks', { since: b0.total }),
      };
    },

    /** T-5151: pick track at `p` ([lng, lat] or { edge, slot?, frac? }) via real click, returning the selection bar. The
     * Select tool already in hand keeps its mode (T-5497: Escape would drop it to plain selecting, where a line drawn
     * over the track is picked first); any other tool is dropped. */
    async pickTrack(p, { shift = false, double = false, selectTool = false, mode = null, zoom = null, timeout = 5000 } = {}) {
      if (zoom !== null) await zoomTo(p, zoom);
      const inHand = (await see('toolbar')).tool;
      if (selectTool || mode) {
        await act.tool('select', mode ? { mode } : {});
      } else if (inHand && inHand !== TOOL_LABELS.select) {
        await d.key('Escape');
      }
      await pressAt(p, { shift, double });
      const bar = await until(d, () => see('blueprintBar'), Boolean, { timeout, what: 'the selection bar' }).catch(() => null);
      return { ok: !!bar, bar, picked: await state('picked'), feedback: await see('feedback') };
    },

    /** T-5151: pick one track stroke (0-based from top) in the selection bar's TrackPicture */
    async pickSlot(index) {
      await d.control({ css: '.blueprint-bar .track-picture g.tp-track', nth: index });
      await d.sleep(PRESS_SETTLE_MS);
      return { ok: true, bar: await see('blueprintBar'), picked: await state('picked') };
    },

    /** T-5151: Add a track to the current selection via TrackPicture + (`side`: 'top'|0 or 'bottom'|1) */
    async addTrack({ side, timeout = 8000 } = {}) {
      if (side !== 'top' && side !== 0 && side !== 'bottom' && side !== 1) {
        throw new Error(`addTrack wants side 'top'|0 or 'bottom'|1, got ${side}`);
      }
      const b0 = await state('bonks');
      const e0 = (await state('counts')).edges;
      const idx = side === 'top' || side === 0 ? 0 : 1;
      await until(d, () => see('blueprintBar'), (b) => b?.addSide?.[idx] && !b.addSide[idx].disabled, { timeout, what: `Add a track (${idx === 0 ? 'top' : 'bottom'}) to enable` });
      await d.control({ css: '.blueprint-bar .track-picture button.tp-add', nth: idx });
      await d.sleep(300);
      return {
        ok: true,
        edgesBefore: e0,
        edgesAfter: (await state('counts')).edges,
        bar: await see('blueprintBar'),
        feedback: await see('feedback'),
        bonks: await state('bonks', { since: b0.total }),
      };
    },

    /** T-5151: Flip or set direction on the current selection in `.blueprint-bar`: 'oneWay' | 'twoWay' | 'toggle' | 'flip' | 'reverse' | 'auto' */
    async setDirection(mode = 'oneWay') {
      const b0 = await state('bonks');
      const bar = await see('blueprintBar');
      if (!bar) throw new Error('setDirection wants track picked (.blueprint-bar open)');
      const isOneWay = !!bar.pressed['Run trains one way'];
      if (mode === 'toggle' || (mode === 'oneWay' && !isOneWay) || (mode === 'twoWay' && isOneWay)) {
        await d.control({ name: 'Run trains one way', within: '.blueprint-bar' });
      } else if (mode === 'flip' || mode === 'reverse') {
        await d.control({ name: 'Reverse direction', within: '.blueprint-bar' });
      } else if (mode === 'auto') {
        await d.control({ name: 'Use automatic way', within: '.blueprint-bar' });
      } else if (mode !== 'oneWay' && mode !== 'twoWay') {
        throw new Error(`setDirection wants oneWay | twoWay | toggle | flip | reverse | auto, got ${mode}`);
      }
      await d.sleep(200);
      return { ok: true, bar: await see('blueprintBar'), feedback: await see('feedback'), bonks: await state('bonks', { since: b0.total }) };
    },

    async splitTrack(p, { timeout = 8000 } = {}) {
      const b0 = await state('bonks');
      const before = await state('counts');
      await d.key('p');
      await pressAt(p);
      const ok = await until(d, () => state('counts'), (c) => c.nodes > before.nodes, { timeout, what: 'the track to split' }).then(() => true, () => false);
      return {
        ok,
        nodesBefore: before.nodes,
        nodesAfter: (await state('counts')).nodes,
        feedback: await see('feedback'),
        bonks: await state('bonks', { since: b0.total }),
      };
    },

    /** T-5151: Move a blueprint or selected built node/station by dragging `from` -> `to`; optional `selectFirst`, `confirm`: 'construct'|'discard' */
    async moveNode(from, to, { steps = 12, selectFirst = false, confirm = null, holdMs = 100 } = {}) {
      const b0 = await state('bonks');
      const p0 = await resolvePoint(from);
      const p1 = await resolvePoint(to);
      if (selectFirst) {
        if ((await see('toolbar')).tool) await d.key('Escape');
        await pressAt(p0);
        await d.sleep(200);
      }
      const res = await act.drag(p0, p1, { steps, holdMs });
      if (confirm === 'construct') {
        const panel = await see('panel');
        if (panel?.buttons?.some((b) => b.startsWith('Construct move'))) {
          await d.control({ name: 'Construct move', exact: false, within: '#inspector' });
        } else {
          await act.construct();
        }
        await d.sleep(300);
      } else if (confirm === 'discard') {
        await d.control({ name: 'Discard move', exact: false, within: '#inspector' });
        await d.sleep(300);
      }
      return {
        ok: true,
        from: p0, to: p1,
        movePlan: await state('movePlan'),
        feedback: await see('feedback'),
        bonks: await state('bonks', { since: b0.total }),
        drag: res,
      };
    },

    /** T-5151: Draw a 2-click crossover (single track from `from` to `to`, each [lng, lat] or { edge, slot, frac }) via real pointer presses */
    async drawCrossover(from, to, { settleMs = 400, timeout = 20000 } = {}) {
      const b0 = await state('bonks');
      const p0 = await resolvePoint(from);
      const p1 = await resolvePoint(to);
      const tb = await see('toolbar');
      if (tb.tool !== 'Track' || !tb.pressed['Single track']) await act.tool('track', { tracks: 1 });
      const res = await act.drawTrack([p0, p1], { settleMs, timeout });
      return { ...res, from: p0, to: p1, bonks: await state('bonks', { since: b0.total }) };
    },

    /** T-5151: Enter or exit stop-editing mode on the open line panel */
    async editStops(on = true) {
      const panel = await see('panel');
      if (!panel) throw new Error('editStops wants a line panel open');
      const editing = panel.buttons.includes('Stop editing');
      if (on && !editing) await d.control({ name: 'Edit stops', within: '#inspector' });
      else if (!on && editing) await d.control({ name: 'Stop editing', within: '#inspector' });
      await d.sleep(150);
      return see('exactStops');
    },

    /** T-5151: Toggle "Use exact stops" on the open line panel */
    async setExactStops(on = true, { timeout = 5000 } = {}) {
      const cur = await see('exactStops');
      if (!cur?.hasToggle) throw new Error('Use exact stops toggle not visible (open a rail line and enter Edit stops)');
      if (cur.exact !== !!on) {
        await d.control({ css: '#inspector button.exact-toggle' });
        await until(d, () => see('exactStops'), (x) => x?.exact === !!on, { timeout, what: `Use exact stops -> ${on}` });
      }
      return see('exactStops');
    },

    /** T-5151: Add a rail waypoint at `at` ([lng, lat] or { edge, slot?, frac? }) while editing stops (`afterStop`: station name in exact-stops mode) */
    async addWaypoint(atPt, { afterStop = null, zoom = null, timeout = 8000 } = {}) {
      const b0 = await state('bonks');
      const point = placement(atPt);
      if (zoom !== null) await zoomTo(point, zoom);
      const beforeVias = (await see('exactStops'))?.vias?.length ?? 0;
      if (afterStop) {
        await d.control({ name: `Add a waypoint after ${afterStop}`, within: '#inspector' });
        await d.sleep(100);
      } else if (d.input === 'touch') {
        await d.control({ name: 'Waypoint', within: '#tool-notes' });
      }
      await pressAt(point, { shift: !afterStop });
      // T-5237: a refusal (the knock) ends the wait too, while its notice still shows
      const got = await until(d, async () => ({ vias: (await see('exactStops'))?.vias?.length ?? 0, knocks: (await state('bonks', { since: b0.total })).knocks }), (x) => x.vias > beforeVias || x.knocks > 0, { timeout, what: 'waypoint to be added' }).catch(() => null);
      const ok = !!got && got.vias > beforeVias;
      return { ok, exactStops: await see('exactStops'), feedback: await see('feedback'), bonks: await state('bonks', { since: b0.total }) };
    },

    /** T-5151: Remove a rail waypoint by 0-based index in the open line panel */
    async removeWaypoint(index = 0) {
      const b0 = await state('bonks');
      await d.control({ name: 'Remove waypoint', within: '#inspector', nth: index });
      await d.sleep(250);
      return { ok: true, exactStops: await see('exactStops'), feedback: await see('feedback'), bonks: await state('bonks', { since: b0.total }) };
    },

    /** T-5151: In exact-stops editing mode, arm "Add a stop after <name>" and click the station at `stationAt` */
    async addExactStop(afterStop, stationAt, { zoom = null, timeout = 8000 } = {}) {
      const b0 = await state('bonks');
      const before = (await see('exactStops'))?.stops?.length ?? 0;
      await d.control({ name: `Add a stop after ${afterStop}`, within: '#inspector' });
      await d.sleep(100);
      const pt = await resolvePoint(stationAt);
      if (zoom !== null) await act.camera(pt, zoom);
      await pressAt(pt);
      const got = await until(d, async () => ({ stops: (await see('exactStops'))?.stops?.length ?? 0, knocks: (await state('bonks', { since: b0.total })).knocks }), (x) => x.stops > before || x.knocks > 0, { timeout, what: `exact stop after ${afterStop}` }).catch(() => null);
      const ok = !!got && got.stops > before;
      return { ok, exactStops: await see('exactStops'), feedback: await see('feedback'), bonks: await state('bonks', { since: b0.total }) };
    },

    /** T-5151: Click or drag a platform edge in the station panel's `.platform-picture` (`slotIndex`: index in see.platformPicture().slots) */
    async platformEdge(slotIndex, { dragToGap = null, steps = 10 } = {}) {
      const b0 = await state('bonks');
      const pic = await see('platformPicture');
      if (!pic) throw new Error('platformEdge wants a station panel with .platform-picture open');
      const sl = pic.slots[slotIndex];
      if (!sl || !sl.hasPlatform) throw new Error(`no platform control at slotIndex ${slotIndex}`);
      const srcCss = `#inspector .platform-picture .pp-slot >> nth=${slotIndex} >> .pp-platform`;
      if (dragToGap !== null) {
        const dstCss = typeof dragToGap === 'number'
          ? `#inspector .platform-picture .pp-slot >> nth=${dragToGap}`
          : `#inspector .platform-picture .pp-slot[data-gap="${dragToGap}"] >> nth=0`;
        const bSrc = await d.box({ css: srcCss });
        const bDst = await d.box({ css: dstCss });
        await d.drag(bSrc.x + bSrc.width / 2, bSrc.y + bSrc.height / 2, bDst.x + bDst.width / 2, bDst.y + bDst.height / 2, { steps, holdMs: 80 });
      } else {
        await d.control({ css: srcCss });
      }
      await d.sleep(250);
      return { ok: true, picture: await see('platformPicture'), feedback: await see('feedback'), bonks: await state('bonks', { since: b0.total }) };
    },

    /** T-5151: Toggle a station upgrade in `#inspector .upgrades` by its aria-label (e.g. 'Terminal', 'Passing tracks', 'Park and ride', 'Waiting room', 'Passage', 'Station building') */
    async stationUpgrade(name, on = undefined) {
      const b0 = await state('bonks');
      const list = await see('upgrades');
      if (!list) throw new Error('stationUpgrade wants a station panel with .upgrades open');
      const cur = list.find((u) => u.name === name);
      if (!cur) throw new Error(`no upgrade "${name}" in station panel; have ${list.map((u) => u.name).join(', ')}`);
      if (on === undefined || cur.pressed !== !!on) {
        await d.control({ name, within: '#inspector .upgrades' });
        await d.sleep(250);
      }
      return { ok: true, upgrades: await see('upgrades'), feedback: await see('feedback'), bonks: await state('bonks', { since: b0.total }) };
    },
  };

  return {
    act,
    see: {
      panel: () => see('panel'),
      line: () => see('line'),
      money: () => see('money'),
      notes: () => see('notes'),
      status: () => see('status'),
      toolbar: () => see('toolbar'),
      blueprintBar: () => see('blueprintBar'),
      platformPicture: () => see('platformPicture'),
      upgrades: () => see('upgrades'),
      exactStops: () => see('exactStops'),
      tags: () => see('tags'),
      feedback: () => see('feedback'),
      invariants: () => see('invariants'),
    },
    state: {
      counts: () => state('counts'),
      lines: () => state('lines'),
      line: async (which) => pickOne(await state('lines', { detail: true }), which, 'line', which == null ? await state('selection') : null),
      stations: (opts) => state('stations', opts ?? {}),
      station: async (which) => {
        const s = pickOne(await state('stations', {}), which, 'station', which == null ? await state('selection') : null);
        return { ...s, at: [s.lng, s.lat] };
      },
      edgeIds: () => state('edgeIds'),
      edgesFrom: (from = 0) => state('edgesFrom', Array.isArray(from) ? { before: from } : { from }),
      drawing: () => state('drawing'),
      demand: () => state('demand'),
      selection: () => state('selection'),
      picked: () => state('picked'),
      movePlan: () => state('movePlan'),
      bonks: (opts) => state('bonks', opts ?? {}),
      trackPoint: async (opts) => resolved(await state('trackPoint', opts), opts),
      snapTargets: (opts) => state('snapTargets', opts ?? {}),
      snapAt: (p) => state('snapAt', p),
      dragHandles: () => state('dragHandles'),
      view: () => state('view'),
      money: () => state('money'),
      lastLoad: () => state('lastLoad'),
      trips: (opts) => state('trips', opts ?? {}),
      clock: () => state('clock'),
      bubbles: (opts) => state('bubbles', opts ?? {}),
    },
    /** page px of lon/lat points, each with `onMap` (a press there reaches the map) or `cover` */
    toScreen: (pts) => state('toScreen', pts),
    /** lon/lat of page px points */
    toLngLat: (xys) => state('toLngLat', xys),
    mapIdle,
    until: (get, ok, opts) => until(d, get, ok, opts),
  };
}
