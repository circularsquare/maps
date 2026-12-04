// T-5152: Headless Chrome session manager for the local MCP server.
// Wraps checks/lib/play.mjs with browser-level network guards, lazy CPU core-ledger claims,
// idle/session auto-shutdown, visible-clock controls, and sanitized player-only results
// (never exposing g.state, g.page, or arbitrary page JS).

import { readFileSync } from 'node:fs';
import { relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { corePlan } from '../checks/cores.mjs';
import { launchGames } from '../checks/lib/play.mjs';
import {
  assertLngLat,
  assertSafeControl,
  assertSafeName,
  assertSafeTab,
  installNetworkGuards,
  resolveAllowedSave,
  SCREENSHOT_REGIONS,
  SessionLimiter,
  writeSafeOutput,
} from './guards.mjs';

const REGISTRY_PATH = fileURLToPath(new URL('../app/src/game/registry.json', import.meta.url));
const REPO_ROOT = fileURLToPath(new URL('../../', import.meta.url));
// The same folder tools/claude_play.py keeps its logs in, so Anita finds shots and saves beside the report.
export const PLAY_OUTPUT_ROOT = fileURLToPath(new URL('../../artifacts/trainworld/claude-play/', import.meta.url));
const repoPath = (abs) => relative(REPO_ROOT, abs).split('\\').join('/');
const DEFAULT_URL = 'https://trainsworld.com/';

/** Visible-only DOM read of the TopBar clock and speed buttons (no internal g.state). */
const SEE_CLOCK = () => {
  const top = document.querySelector('#topbar');
  if (!top) return null;
  const txt = (e) => (e?.innerText ?? '').replace(/\s+/g, ' ').trim();
  const pauseBtn = top.querySelector('.group.speed button[aria-label="Pause"]');
  const rateBtn = top.querySelector('.group.speed button.rate');
  const legacy = !!rateBtn?.classList.contains('legacy');
  const slowerBtn = top.querySelector('.group.speed button[aria-label^="Slower"]');
  const fasterBtn = top.querySelector('.group.speed button[aria-label^="Faster"]');
  const clockEl = top.querySelector('.clock');
  const tipEl = clockEl?.querySelector('[data-tip]') ?? clockEl;
  const paused = pauseBtn ? pauseBtn.classList.contains('on') : null;
  const held = pauseBtn ? pauseBtn.classList.contains('held') : false;
  let speed = txt(rateBtn) || null;
  if (legacy) {
    const onBtn = top.querySelector('.group.speed button.on:not([aria-label="Pause"])');
    const lbl = onBtn?.getAttribute('aria-label') ?? '';
    if (/^Normal speed/i.test(lbl)) speed = '1x';
    else if (/^4x\b/i.test(lbl)) speed = '4x';
    else if (onBtn === rateBtn) speed = txt(rateBtn) || '16x';
    else if (paused) speed = 'paused';
  }
  return {
    running: paused === null ? null : !paused,
    held,
    legacy,
    speed,
    speedTip: rateBtn?.getAttribute('data-tip') ?? null,
    canSlower: slowerBtn ? !slowerBtn.disabled : legacy,
    canFaster: fasterBtn ? !fasterBtn.disabled : legacy,
    timeText: txt(clockEl) || null,
    dateTip: tipEl?.getAttribute('data-tip') ?? null,
  };
};

/** Page-busy check for lazy core release (matches checks/play.mjs). */
const PAGE_BUSY = () => {
  const d = window.twDemand, v = d?.view?.();
  return !v || !v.final || !!d.client?.waiting || !!window.tw?.clock?.running?.peek?.();
};

/** Parse visible speed text like "1x", "16x", "real", "4real" into its numeric multiple. */
function parseSpeedLabel(label) {
  if (!label) return null;
  const s = label.trim().toLowerCase();
  if (s === 'real') return 1 / 60;
  if (s === '4real') return 4 / 60;
  const m = /^(\d+(?:\.\d+)?)x$/i.exec(s);
  return m ? Number(m[1]) : null;
}

let CITIES_CACHE = null;
function loadCities() {
  if (CITIES_CACHE) return CITIES_CACHE;
  const reg = JSON.parse(readFileSync(REGISTRY_PATH, 'utf8'));
  CITIES_CACHE = (reg.cities ?? []).map((c) => ({
    id: c.id,
    name: c.name,
    kind: c.kind ?? 'city',
    country: c.country ?? null,
    realm: c.realm ?? null,
    center: c.center,
    zoom: c.zoom,
  }));
  return CITIES_CACHE;
}

export class McpPlaySession {
  constructor(opts = {}) {
    this.url = opts.url || process.env.TW_MCP_URL || DEFAULT_URL;
    this.allowSaves = opts.allowSaves ?? [];
    this.limiter = new SessionLimiter({
      maxRpm: opts.maxRpm ?? process.env.TW_MCP_MAX_RPM ?? 60,
      maxSessionMin: opts.maxSessionMin ?? process.env.TW_MCP_MAX_SESSION_MIN ?? 30,
      idleMin: opts.idleMin ?? process.env.TW_MCP_IDLE_MIN ?? 15,
    });
    if (opts.cores && !process.env.TW_CORES && !process.env.TW_CORES_WANT) {
      process.env.TW_CORES_WANT = String(opts.cores);
    }
    this.plan = null;
    this.lease = null;
    this.games = null;
    this.g = null;
    this.currentCity = null;
    this.currentMode = null;
    this.inFlight = 0;
    this.quietSince = 0;
    this.ticking = false;
    this.closing = false;
    this.netStats = { blocked: 0, lastBlocked: null };
    this.outputRoot = opts.outputRoot ?? PLAY_OUTPUT_ROOT;
    this.shotCount = 0;
    this._tickTimer = null;
    this._idleTimer = null;
  }

  _startTimers() {
    if (!this._tickTimer && this.lease) {
      this._tickTimer = setInterval(() => this._tickCores(), 2000);
      this._tickTimer.unref();
    }
    if (!this._idleTimer) {
      this._idleTimer = setInterval(() => {
        if (this.g && (this.limiter.isIdle() || this.limiter.isExpired())) {
          process.stderr.write(`[trainworld-mcp] closing game (${this.limiter.isExpired() ? 'session limit' : 'idle timeout'})\n`);
          this.closeGame().catch(() => {});
        }
      }, 15_000);
      this._idleTimer.unref();
    }
  }

  async _tickCores() {
    if (this.ticking || this.closing || !this.lease) return;
    this.ticking = true;
    try {
      const working = this.inFlight > 0 || (this.g ? await this.g.page.evaluate(PAGE_BUSY).catch(() => false) : false);
      if (working) {
        this.quietSince = 0;
        if (!this.lease.held) this.lease.take().catch(() => {});
      } else if (this.lease.held) {
        this.quietSince ||= Date.now();
        if (Date.now() - this.quietSince > 8000) {
          this.lease.drop();
          this.quietSince = 0;
        }
      }
    } finally {
      this.ticking = false;
    }
  }

  /** Run a tool callback with rate/session limits, single-flight serialization, and lazy core lease. */
  async withGuard(fn, { needsGame = true } = {}) {
    this.limiter.checkAndRecord();
    if (this.inFlight > 0) {
      throw new Error('another tool call is currently running; wait for it to finish before sending the next call');
    }
    if (needsGame && !this.g) {
      throw new Error('no game is open; call new_game first');
    }
    this.inFlight++;
    try {
      if (this.lease) await this.lease.take();
      return await fn();
    } finally {
      this.inFlight--;
    }
  }

  listCities({ search = null, country = null, kind = null, limit = 50 } = {}) {
    let list = loadCities();
    if (country) {
      const cc = String(country).trim().toUpperCase();
      list = list.filter((c) => (c.country ?? '').toUpperCase() === cc);
    }
    if (kind) {
      const k = String(kind).trim().toLowerCase();
      list = list.filter((c) => c.kind === k);
    }
    if (search) {
      const q = String(search).trim().toLowerCase();
      list = list.filter((c) => c.id.toLowerCase().includes(q) || c.name.toLowerCase().includes(q));
    }
    const cap = Math.max(1, Math.min(200, Number(limit) || 50));
    return { total: list.length, shown: Math.min(list.length, cap), cities: list.slice(0, cap) };
  }

  async _ensureChrome({ size = [1400, 900], touch = false } = {}) {
    if (this.games) return;
    this.plan = corePlan({ lazy: true });
    this.lease = this.plan?.lease ?? null;
    if (this.lease) await this.lease.take();
    this.games = await launchGames({ prefix: 'tw-mcp-', size, touch, acceptDownloads: true });
    await installNetworkGuards(this.games.chrome.ctx, this.netStats);
    this._startTimers();
  }

  async newGame({ city = 'nyc', mode = 'normal', paused = true, size = [1400, 900], touch = false, save = null } = {}) {
    const savePath = resolveAllowedSave(save, this.allowSaves);
    const cleanMode = mode === 'sandbox' ? 'sandbox' : 'normal';
    if (!savePath) {
      const found = loadCities().find((c) => c.id === city);
      if (!found) throw new Error(`unknown city "${city}"; call list_cities to see valid ids`);
    }
    if (this.g) {
      await this.g.close().catch(() => {});
      this.g = null;
    }
    const w = Math.max(400, Math.min(1920, Number(size?.[0]) || 1400));
    const h = Math.max(400, Math.min(1200, Number(size?.[1]) || 900));
    await this._ensureChrome({ size: [w, h], touch: !!touch });
    const t0 = Date.now();
    this.g = await this.games.open({
      url: this.url,
      city: savePath ? null : city,
      save: savePath,
      saveVia: 'panel',
      mode: cleanMode === 'sandbox' ? 'sandbox' : null,
      paused: paused !== false,
      query: { acct: 'off' },
      lang: 'en',
      touch: !!touch,
    });
    this.currentCity = savePath ? null : city;
    this.currentMode = cleanMode;
    this.g.page.on('crash', () => {
      process.stderr.write('[trainworld-mcp] browser page crashed\n');
      this.g = null;
    });
    return {
      ok: true,
      city: this.currentCity,
      mode: cleanMode,
      loadMs: Date.now() - t0,
      money: await this.g.see.money(),
      clock: await this.readClock(),
      status: await this.g.see.status(),
      limits: this.limiter.summary(),
    };
  }

  async closeGame() {
    if (this.g) {
      await this.g.close().catch(() => {});
      this.g = null;
    }
    this.currentCity = null;
    this.currentMode = null;
    if (this.lease?.held) this.lease.drop();
    return { ok: true, closed: true };
  }

  async shutdown() {
    if (this.closing) return;
    this.closing = true;
    if (this._tickTimer) { clearInterval(this._tickTimer); this._tickTimer = null; }
    if (this._idleTimer) { clearInterval(this._idleTimer); this._idleTimer = null; }
    if (this.g) { await this.g.close().catch(() => {}); this.g = null; }
    if (this.games) { await this.games.close().catch(() => {}); this.games = null; }
    if (this.lease?.held) this.lease.drop();
  }

  /** Player-visible clock state read from the TopBar DOM. */
  async readClock() {
    return this.g.page.evaluate(SEE_CLOCK);
  }

  /**
   * Drive the game clock through the real TopBar UI buttons:
   * - `action`: 'play' | 'pause' | 'status'
   * - `speed`: 'slower' | 'faster' | number (target multiple like 1, 4, 16, 64, 100)
   */
  async setClock({ action = null, speed = null } = {}) {
    let cur = await this.readClock();
    if (!cur) throw new Error('top bar clock is not visible');

    if (action === 'pause' && cur.running) {
      await this.g.driver.control({ name: 'Pause', within: '#topbar' });
      await this.g.driver.sleep(100);
    } else if (action === 'play' && !cur.running) {
      await this.g.driver.control({ name: 'Pause', within: '#topbar' });
      await this.g.driver.sleep(100);
    }

    if (cur.legacy) {
      if (speed === 'slower') {
        const curMult = parseSpeedLabel(cur.speed) ?? 1;
        if (curMult > 4) await this.g.driver.control({ name: '4x speed', within: '#topbar' });
        else await this.g.driver.control({ name: 'Normal speed', within: '#topbar' });
        await this.g.driver.sleep(100);
      } else if (speed === 'faster') {
        const curMult = parseSpeedLabel(cur.speed) ?? 1;
        if (curMult < 4) await this.g.driver.control({ name: '4x speed', within: '#topbar' });
        else await this.g.driver.control({ css: '#topbar .group.speed button.rate.legacy' });
        await this.g.driver.sleep(100);
      } else if (typeof speed === 'number' && Number.isFinite(speed) && speed > 0) {
        if (speed <= 1.5) await this.g.driver.control({ name: 'Normal speed', within: '#topbar' });
        else if (speed <= 6) await this.g.driver.control({ name: '4x speed', within: '#topbar' });
        else await this.g.driver.control({ css: '#topbar .group.speed button.rate.legacy' });
        await this.g.driver.sleep(100);
      }
      if (action === 'pause') {
        cur = await this.readClock();
        if (cur.running) {
          await this.g.driver.control({ name: 'Pause', within: '#topbar' });
          await this.g.driver.sleep(100);
        }
      }
      return { ok: true, clock: await this.readClock() };
    }

    if (speed === 'slower') {
      await this.g.driver.control({ name: 'Slower (,)', within: '#topbar' });
      await this.g.driver.sleep(100);
    } else if (speed === 'faster') {
      await this.g.driver.control({ name: 'Faster (.)', within: '#topbar' });
      await this.g.driver.sleep(100);
    } else if (typeof speed === 'number' && Number.isFinite(speed) && speed > 0) {
      for (let i = 0; i < 24; i++) {
        cur = await this.readClock();
        const nowMult = parseSpeedLabel(cur.speed);
        if (nowMult === null || Math.abs(nowMult - speed) <= Math.max(0.02, speed * 0.15)) break;
        if (nowMult < speed && cur.canFaster) {
          await this.g.driver.control({ name: 'Faster (.)', within: '#topbar' });
        } else if (nowMult > speed && cur.canSlower) {
          await this.g.driver.control({ name: 'Slower (,)', within: '#topbar' });
        } else {
          break;
        }
        await this.g.driver.sleep(60);
      }
      // stepping speed starts the clock in the app; honour explicit action='pause' if asked
      if (action === 'pause') {
        cur = await this.readClock();
        if (cur.running) {
          await this.g.driver.control({ name: 'Pause', within: '#topbar' });
          await this.g.driver.sleep(100);
        }
      }
    }

    return { ok: true, clock: await this.readClock() };
  }

  /** Wait for `days` in-game days to elapse while the clock runs. */
  async waitDays({ days = 1, timeout_s = 120 } = {}) {
    const n = Number(days);
    if (!(n > 0) || n > 30) throw new Error('days must be between 0 (exclusive) and 30');
    const timeoutMs = Math.max(1000, Math.min(170_000, (Number(timeout_s) || 120) * 1000));
    const vis = await this.readClock();
    if (!vis?.running) {
      throw new Error('clock is paused; call clock with action="play" before wait_days');
    }
    const t0 = Date.now();
    const c0 = await this.g.until(
      () => this.g.state.clock(),
      (c) => c.running && !c.held,
      { timeout: timeoutMs, every: 250, what: 'the clock to start running (not held)' },
    );
    const leftMs = Math.max(1000, timeoutMs - (Date.now() - t0));
    const target = c0.now + n * 86400;
    const c1 = await this.g.until(
      () => this.g.state.clock(),
      (c) => c.now >= target,
      { timeout: leftMs, every: 500, what: `${n} in-game day(s)` },
    );
    return {
      ok: true,
      daysWaited: Math.round(((c1.now - c0.now) / 86400) * 100) / 100,
      clock: await this.readClock(),
      money: await this.g.see.money(),
      status: await this.g.see.status(),
    };
  }

  /** Wait for trip calculation to finish (returns player-visible status & money only). */
  async waitDemand({ timeout_s = 90 } = {}) {
    const timeout = Math.max(1000, Math.min(170_000, (Number(timeout_s) || 90) * 1000));
    await this.g.waitDemand({ polling: 250, timeout });
    return {
      ok: true,
      status: await this.g.see.status(),
      money: await this.g.see.money(),
      clock: await this.readClock(),
    };
  }

  /**
   * Capture a PNG of the viewport, a lon/lat box, or an allowlisted UI region, returned inline and also kept as
   * shots/<name>.png under the claude-play folder (an auto name when `name` is omitted).
   */
  async screenshot({ box = null, region = null, pad = 20, name = null } = {}) {
    if (name != null) assertSafeName(name);
    let buf;
    if (region) {
      const sel = SCREENSHOT_REGIONS[region];
      if (!sel) throw new Error(`unknown region "${region}"; allowed: ${Object.keys(SCREENSHOT_REGIONS).join(', ')}`);
      const loc = this.g.page.locator(sel).first();
      if (!(await loc.isVisible().catch(() => false))) {
        throw new Error(`region "${region}" is not currently visible`);
      }
      buf = await loc.screenshot({ type: 'png' });
    } else if (box) {
      if (!Array.isArray(box) || box.length !== 2) throw new Error('box must be [[west, south], [east, north]]');
      const sw = assertLngLat(box[0], 'box[0]');
      const ne = assertLngLat(box[1], 'box[1]');
      const clip = await this.g.driver.state('clipOf', { box: [sw, ne], pad: Math.max(0, Math.min(200, Number(pad) || 0)) });
      if (!clip) throw new Error('the requested box is not in view; move the camera first');
      buf = await this.g.page.screenshot({ type: 'png', clip });
    } else {
      buf = await this.g.page.screenshot({ type: 'png' });
    }
    this.shotCount++;
    const stamp = new Date().toISOString().replace(/[-:]/g, '').replace(/\..*$/, '').replace('T', '-');
    const file = writeSafeOutput(this.outputRoot, 'shots', name ?? `shot-${stamp}-${this.shotCount}`, buf);
    return {
      base64: buf.toString('base64'),
      mimeType: 'image/png',
      bytes: buf.length,
      path: repoPath(file),
    };
  }

  /** Download the open game through the game's own save export and keep it as saves/<name>.save. */
  async exportSave({ name } = {}) {
    assertSafeName(name);
    const page = this.g.page;
    const [download] = await Promise.all([
      page.waitForEvent('download', { timeout: 60_000 }).catch(() => {
        throw new Error('the game made no .save download within 60 s (see read_status for its message)');
      }),
      // the message the Saves panel's Download button sends; the Saves tab itself stays blocked
      page.evaluate(() => window.tw.client.post({ kind: 'export' })),
    ]);
    const failure = await download.failure();
    if (failure) throw new Error(`the game's save download failed: ${failure}`);
    if (!/\.save$/i.test(download.suggestedFilename())) throw new Error('the game did not download a .save file');
    const bytes = readFileSync(await download.path());
    await download.delete().catch(() => {});
    const file = writeSafeOutput(this.outputRoot, 'saves', name, bytes);
    return { ok: true, path: repoPath(file), bytes: bytes.length };
  }

  // ---- Safe player-action wrappers (sanitize outputs so no internal IDs / g.state leak) ----

  async camera({ lngLat, zoom, bearing, pitch }) {
    const pt = assertLngLat(lngLat, 'lngLat');
    await this.g.act.camera(pt, zoom, { bearing, pitch });
    return { ok: true, center: pt, zoom: zoom ?? null };
  }

  async openTab({ tab }) {
    const key = assertSafeTab(tab);
    await this.g.act.tab(key);
    return { ok: true, tab: key };
  }

  async pickTool({ name, ...opts }) {
    if (!['track', 'station', 'delete', 'select'].includes(name)) {
      throw new Error(`tool name must be track | station | delete | select, got "${name}"`);
    }
    const tb = await this.g.act.tool(name, opts);
    return { ok: true, toolbar: tb };
  }

  async drawTrack({ points, settleMs = 400 }) {
    if (!Array.isArray(points) || points.length < 2) throw new Error('points must be an array of at least two [lng, lat] pairs');
    if (points.length > 25) throw new Error('at most 25 points per draw_track call');
    const clean = points.map((p, i) => assertLngLat(p, `points[${i}]`));
    const res = await this.g.act.drawTrack(clean, { settleMs: Math.max(0, Math.min(2000, Number(settleMs) || 400)) });
    return {
      ok: res.ok,
      segments: res.segments.map((s) => ({
        ok: s.ok,
        addedPieces: s.edges?.length ?? 0,
        ghost: s.ghost,
        notes: s.notes,
      })),
    };
  }

  async drawCrossover({ from, to }) {
    const p0 = assertLngLat(from, 'from');
    const p1 = assertLngLat(to, 'to');
    const res = await this.g.act.drawCrossover(p0, p1);
    return {
      ok: res.ok,
      from: res.from,
      to: res.to,
      segments: res.segments.map((s) => ({ ok: s.ok, addedPieces: s.edges?.length ?? 0, ghost: s.ghost, notes: s.notes })),
      knock: (res.bonks?.knocks ?? 0) > 0,
    };
  }

  async placeStation({ point }) {
    const p = assertLngLat(point, 'point');
    const res = await this.g.act.placeStation(p);
    if (!res.ok) return { ok: false, notes: res.notes ?? [] };
    return { ok: true, name: res.name, lngLat: [res.lng, res.lat] };
  }

  async construct() {
    await this.g.act.construct();
    return { ok: true, money: await this.g.see.money(), notes: await this.g.see.notes() };
  }

  async pickTrack({ point, shift = false, double = false, mode = null, zoom = null }) {
    const p = assertLngLat(point, 'point');
    const res = await this.g.act.pickTrack(p, { shift: !!shift, double: !!double, mode: mode ?? null, zoom: zoom ?? null });
    return { ok: res.ok, bar: res.bar, feedback: res.feedback };
  }

  async pickSlot({ index }) {
    const res = await this.g.act.pickSlot(Number(index));
    return { ok: res.ok, bar: res.bar };
  }

  async addTrack({ side = null } = {}) {
    const res = await this.g.act.addTrack({ side });
    return { ok: res.ok, bar: res.bar, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async setDirection({ mode }) {
    const res = await this.g.act.setDirection(mode);
    return { ok: res.ok, bar: res.bar, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async setOnlyFor({ lines }) {
    const res = await this.g.act.setOnlyFor(lines ?? []);
    return { ok: res.ok, bar: res.bar, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async makeTracks({ tracks, rebuild = true }) {
    const res = await this.g.act.makeTracks(Number(tracks), { rebuild: rebuild !== false });
    return { ok: res.ok, bar: res.bar, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async splitTrack({ point = null, viaButton = false } = {}) {
    const p = point ? assertLngLat(point, 'point') : null;
    const res = await this.g.act.splitTrack(p, { viaButton: !!viaButton });
    return { ok: res.ok, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async moveNode({ from, to, selectFirst = false, confirm = null }) {
    const p0 = assertLngLat(from, 'from');
    const p1 = assertLngLat(to, 'to');
    const res = await this.g.act.moveNode(p0, p1, { selectFirst: !!selectFirst, confirm: confirm ?? null });
    return {
      ok: res.ok,
      from: res.from,
      to: res.to,
      hasPendingMove: !!res.movePlan,
      feedback: res.feedback,
      knock: (res.bonks?.knocks ?? 0) > 0,
    };
  }

  async platformEdge({ slotIndex, dragToGap = null }) {
    const res = await this.g.act.platformEdge(Number(slotIndex), { dragToGap });
    return { ok: res.ok, picture: res.picture, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async stationUpgrade({ name, on = undefined }) {
    const res = await this.g.act.stationUpgrade(String(name), on);
    return { ok: res.ok, upgrades: res.upgrades, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async newLine({ stops, name = null, zoom = 15 }) {
    if (!Array.isArray(stops) || stops.length < 2) throw new Error('stops must be an array of at least two [lng, lat] pairs');
    if (stops.length > 40) throw new Error('at most 40 stops per new_line call');
    const clean = stops.map((p, i) => assertLngLat(p, `stops[${i}]`));
    const line = await this.g.act.newLine(clean, { name: name ?? null, zoom: zoom ?? 15 });
    return {
      ok: true,
      name: line?.name ?? name,
      stopsCount: line?.stops?.length ?? clean.length,
      panel: await this.g.see.panel(),
      line: await this.g.see.line(),
    };
  }

  async openLine({ name }) {
    const panel = await this.g.act.openLine(String(name));
    return { ok: true, panel, line: await this.g.see.line() };
  }

  async setTrains({ levels, line = null }) {
    if (!Array.isArray(levels) || !levels.length || levels.length > 5) {
      throw new Error('levels must be an array of train counts, e.g. [3, 2, 2]');
    }
    if (line) await this.g.act.openLine(String(line));
    const lineView = await this.g.act.setTrains(levels);
    return { ok: true, line: lineView };
  }

  async editStops({ on = true, exact = undefined } = {}) {
    let res = await this.g.act.editStops(!!on);
    if (exact !== undefined) res = await this.g.act.setExactStops(!!exact);
    return { ok: true, exactStops: res };
  }

  async addWaypoint({ point, afterStop = null, zoom = null }) {
    const p = assertLngLat(point, 'point');
    const res = await this.g.act.addWaypoint(p, { afterStop: afterStop ?? null, zoom: zoom ?? null });
    return { ok: res.ok, exactStops: res.exactStops, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async removeWaypoint({ index = 0 } = {}) {
    const res = await this.g.act.removeWaypoint(Number(index));
    return { ok: res.ok, exactStops: res.exactStops, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async addExactStop({ afterStop, stationAt, zoom = null }) {
    const p = assertLngLat(stationAt, 'stationAt');
    const res = await this.g.act.addExactStop(String(afterStop), p, { zoom: zoom ?? null });
    return { ok: res.ok, exactStops: res.exactStops, feedback: res.feedback, knock: (res.bonks?.knocks ?? 0) > 0 };
  }

  async selectAt({ point }) {
    const p = assertLngLat(point, 'point');
    const panel = await this.g.act.selectAt(p);
    return { ok: true, panel, blueprintBar: await this.g.see.blueprintBar() };
  }

  async hover({ point }) {
    const p = assertLngLat(point, 'point');
    const res = await this.g.act.hover(p);
    return {
      ok: true,
      lngLat: res.lngLat,
      snap: res.snap ? { kind: res.snap.kind, lngLat: res.snap.lngLat, connect: res.snap.connect } : null,
      feedback: res.feedback,
    };
  }

  async press({ point, shift = false, ctrl = false, double = false, button = 'left' }) {
    const p = assertLngLat(point, 'point');
    await this.g.act.press(p, { shift: !!shift, ctrl: !!ctrl, double: !!double, button });
    return { ok: true, feedback: await this.g.see.feedback() };
  }

  async click({ name, within = null, role = 'button', exact = true, nth = undefined, shift = false, ctrl = false }) {
    assertSafeControl(name, within);
    await this.g.act.click(String(name), { within: within ?? undefined, role, exact, nth, shift: !!shift, ctrl: !!ctrl });
    return { ok: true, feedback: await this.g.see.feedback() };
  }

  async typeText({ name, text, within = null, exact = false, nth = undefined }) {
    assertSafeControl(name, within);
    await this.g.act.type(String(name), String(text), { within: within ?? undefined, exact, nth });
    return { ok: true, feedback: await this.g.see.feedback() };
  }

  async key({ combo }) {
    const k = String(combo ?? '').trim();
    if (!k || k.length > 30) throw new Error('invalid key combo');
    await this.g.act.key(k);
    return { ok: true, feedback: await this.g.see.feedback() };
  }

  // ---- Safe player-visible reads (`see.*` only) ----

  async readPanel() { return this.g.see.panel(); }
  async readLine() { return this.g.see.line(); }
  async readMoney() { return this.g.see.money(); }
  async readToolbar() { return this.g.see.toolbar(); }
  async readSelectionBar() { return this.g.see.blueprintBar(); }
  async readExactStops() { return this.g.see.exactStops(); }

  async readStationDetails() {
    return {
      panel: await this.g.see.panel(),
      platformPicture: await this.g.see.platformPicture(),
      upgrades: await this.g.see.upgrades(),
    };
  }

  async readStatus() {
    return {
      city: this.currentCity,
      mode: this.currentMode,
      status: await this.g.see.status(),
      clock: await this.readClock(),
      money: await this.g.see.money(),
      feedback: await this.g.see.feedback(),
      blockedRequests: this.netStats.blocked,
      limits: this.limiter.summary(),
    };
  }
}
