// T-5152: Security, network, control, save-file, and rate/session guards for the local MCP server.
// Outside agents must play through real pointer and UI actions only: no g.state, no arbitrary page JS,
// no sign-in or account access, no server writes (saves, leaderboards, community, feedback, pings),
// and no reading arbitrary files from disk.

import { existsSync, mkdirSync, realpathSync, writeFileSync } from 'node:fs';
import { dirname, join, relative, resolve } from 'node:path';

/** Hosts that belong to shonei-server or third-party sign-in providers and are always blocked. */
const BLOCKED_HOSTS = new Set([
  'market.anita.garden',
  'accounts.google.com',
  'apis.google.com',
  'oauth2.googleapis.com',
]);

/** Path prefixes on any host that belong to account, cloud save, leaderboard, community, feedback, or telemetry APIs. */
const BLOCKED_PATH_RE = /^\/(?:noritetsu\/|trainworld\/(?:me|board|boards|score|scores|games|game|community|feedback|ping|crash|achieved|name|flag|flags)(?:\/|$))/i;

/** Methods allowed for browser requests (gameplay is 100% client-side GET/HEAD). */
const SAFE_METHODS = new Set(['GET', 'HEAD', 'OPTIONS']);

/** UI control names that outside agents may never press. */
const BLOCKED_CONTROL_RE = /\b(sign\s*in|sign\s*out|log\s*in|log\s*out|account|leaderboard|leaderboards|community|share\s+(?:network|save|game|diagram)|feedback|report\s+a?\s*bug|cloud|saved\s*games|open\s+a\s+file|export\s+save|delete\s+save|new\s+account)\b/i;

/** Dock tabs outside agents may open. (`saves` is deliberately excluded.) */
export const SAFE_TABS = new Set(['build', 'lines', 'stations', 'money', 'cities', 'settings']);

/** Allowlisted screenshot UI regions (never arbitrary CSS selectors from outside agents). */
export const SCREENSHOT_REGIONS = {
  map: '.maplibregl-canvas-container',
  panel: '#inspector',
  dock: '#dock',
  topbar: '#topbar',
  toolbar: '.tool-bar',
  blueprintBar: '.blueprint-bar',
};

/**
 * Decide whether a browser network request should be blocked.
 * Returns a short reason string if blocked, or null if allowed.
 */
export function blockedRequestReason(urlStr, method = 'GET') {
  const m = String(method || 'GET').toUpperCase();
  if (!SAFE_METHODS.has(m)) return `blocked ${m} request`;
  let u;
  try { u = new URL(urlStr); } catch { return 'blocked malformed URL'; }
  if (u.protocol === 'data:' || u.protocol === 'blob:') return null;
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return `blocked protocol ${u.protocol}`;
  const host = u.hostname.toLowerCase();
  if (BLOCKED_HOSTS.has(host)) return `blocked host ${host}`;
  if ((host === '127.0.0.1' || host === 'localhost') && u.port === '8083') return 'blocked local account server :8083';
  if (BLOCKED_PATH_RE.test(u.pathname)) return `blocked server API path ${u.pathname}`;
  return null;
}

/**
 * Install browser-level network blocking on a Playwright BrowserContext before any page loads.
 * Counts blocked requests in `stats.blocked` for diagnostics.
 */
export async function installNetworkGuards(ctx, stats = { blocked: 0, lastBlocked: null }) {
  await ctx.route('**/*', (route) => {
    const req = route.request();
    const reason = blockedRequestReason(req.url(), req.method());
    if (reason) {
      stats.blocked++;
      stats.lastBlocked = `${reason}: ${req.url().slice(0, 120)}`;
      return route.abort('blockedbyclient');
    }
    return route.continue();
  });
  return stats;
}

/** Validate a dock tab name against the safe allowlist. */
export function assertSafeTab(name) {
  const key = String(name ?? '').trim().toLowerCase();
  if (!SAFE_TABS.has(key)) {
    throw new Error(`tab "${name}" is not allowed; choose one of: ${[...SAFE_TABS].join(', ')}`);
  }
  return key;
}

/** Reject UI click/type targets that could touch sign-in, accounts, saves, sharing, leaderboards, or feedback. */
export function assertSafeControl(name, within = null) {
  const s = String(name ?? '').trim();
  if (!s) throw new Error('control name must be a non-empty string');
  if (BLOCKED_CONTROL_RE.test(s)) {
    throw new Error(`control "${s}" is blocked for outside agents (account/save/server controls are disabled)`);
  }
  if (within != null) {
    const w = String(within).trim();
    if (!/^(#dock|#inspector|#topbar|#tool-notes|\.tool-bar|\.blueprint-bar|\.station-bar|\.track-bar|dialog\.confirmation)(\s|$|[.#\[])/.test(w)) {
      throw new Error(`"within" selector "${w}" is not in the allowed UI containers`);
    }
  }
}

/** Validate a [lng, lat] coordinate pair (rejects internal { edge, slot } aim objects from outside agents). */
export function assertLngLat(p, label = 'point') {
  if (!Array.isArray(p) || p.length !== 2 || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) {
    throw new Error(`${label} must be [lng, lat] numbers`);
  }
  if (p[0] < -180 || p[0] > 180 || p[1] < -85.06 || p[1] > 85.06) {
    throw new Error(`${label} [${p[0]}, ${p[1]}] is out of map bounds`);
  }
  return [Number(p[0]), Number(p[1])];
}

/**
 * Validate a requested save file against the operator's explicit `--allow-save` allowlist.
 * Outside agents can never load arbitrary paths from the filesystem.
 */
export function resolveAllowedSave(requested, allowList) {
  if (!requested) return null;
  if (!allowList || !allowList.length) {
    throw new Error('loading save files is disabled (operator must pass --allow-save <file.save>)');
  }
  const abs = resolve(String(requested));
  const norm = (p) => (process.platform === 'win32' ? p.toLowerCase() : p);
  const ok = allowList.some((allowed) => norm(resolve(allowed)) === norm(abs));
  if (!ok) {
    throw new Error(`save file is not in the operator's --allow-save allowlist`);
  }
  if (!existsSync(abs)) {
    throw new Error(`allowlisted save file does not exist: ${requested}`);
  }
  return abs;
}

/** Output file names outside agents may choose: one path segment, no dots, so no traversal or extension tricks. */
export const SAFE_NAME_RE = /^[a-zA-Z0-9_-]{1,64}$/;
// Windows opens these as devices whatever the extension, so "nul.png" would write nowhere (or somewhere odd).
const WIN_DEVICE_RE = /^(?:con|prn|aux|nul|com\d|lpt\d)$/i;

/** Output sub-folders of the operator's claude-play folder, and the one extension each may hold. */
export const OUTPUT_KINDS = { shots: '.png', saves: '.save' };

/** Validate an outside agent's output file name (a bare single segment like "t5425-before"). */
export function assertSafeName(name) {
  if (typeof name !== 'string' || !SAFE_NAME_RE.test(name) || WIN_DEVICE_RE.test(name)) {
    throw new Error(`name must match ${SAFE_NAME_RE.source} (letters, digits, "_" and "-" only; no paths or dots)`);
  }
  return name;
}

/** The absolute path `<root>/<kind>/<name><ext>`, checked to stay directly inside `<root>/<kind>`. */
export function safeOutputPath(root, kind, name) {
  if (!Object.hasOwn(OUTPUT_KINDS, kind)) throw new Error(`unknown output kind "${kind}"`);
  assertSafeName(name);
  const ext = OUTPUT_KINDS[kind];
  const dir = resolve(root, kind);
  const file = resolve(dir, name + ext);
  const rel = relative(dir, file);
  if (dirname(file) !== dir || rel !== name + ext) throw new Error('output path escapes its folder');
  return { dir, file };
}

/**
 * Write `bytes` to `<root>/<kind>/<name><ext>` without overwriting earlier evidence, refusing a folder that a link
 * redirects outside `root`. Returns the absolute path written.
 */
export function writeSafeOutput(root, kind, name, bytes) {
  const { dir, file } = safeOutputPath(root, kind, name);
  mkdirSync(dir, { recursive: true });
  const realDir = realpathSync(dir);
  if (realDir !== join(realpathSync(root), kind)) {
    throw new Error('output folder resolves outside the claude-play folder');
  }
  try {
    writeFileSync(join(realDir, name + OUTPUT_KINDS[kind]), bytes, { flag: 'wx' });
  } catch (e) {
    if (e?.code === 'EEXIST') throw new Error(`${kind}/${name}${OUTPUT_KINDS[kind]} already exists; choose another name`);
    throw e;
  }
  return file;
}

/**
 * Sliding-window rate limiter + session lifetime cap.
 */
export class SessionLimiter {
  constructor({ maxRpm = 60, maxSessionMin = 30, idleMin = 15 } = {}) {
    this.maxRpm = Math.max(1, Math.min(600, Number(maxRpm) || 60));
    this.maxSessionMs = Math.max(1, Math.min(240, Number(maxSessionMin) || 30)) * 60_000;
    this.idleMs = Math.max(1, Math.min(120, Number(idleMin) || 15)) * 60_000;
    this.startedAt = Date.now();
    this.lastCallAt = Date.now();
    this.calls = [];
    this.totalCalls = 0;
  }

  /** Record a tool call, throwing if the session expired or the per-minute rate limit is exceeded. */
  checkAndRecord(now = Date.now()) {
    if (now - this.startedAt > this.maxSessionMs) {
      throw new Error(`session time limit reached (${Math.round(this.maxSessionMs / 60_000)} min); restart the MCP server for a new session`);
    }
    const cutoff = now - 60_000;
    while (this.calls.length && this.calls[0] <= cutoff) this.calls.shift();
    if (this.calls.length >= this.maxRpm) {
      const retryInS = Math.max(1, Math.ceil((this.calls[0] + 60_000 - now) / 1000));
      throw new Error(`rate limit exceeded (${this.maxRpm} calls/min); retry in ${retryInS} s`);
    }
    this.calls.push(now);
    this.totalCalls++;
    this.lastCallAt = now;
  }

  isIdle(now = Date.now()) {
    return now - this.lastCallAt > this.idleMs;
  }

  isExpired(now = Date.now()) {
    return now - this.startedAt > this.maxSessionMs;
  }

  summary(now = Date.now()) {
    const cutoff = now - 60_000;
    const recent = this.calls.filter((t) => t > cutoff).length;
    return {
      totalCalls: this.totalCalls,
      callsLastMinute: recent,
      maxRpm: this.maxRpm,
      sessionRemainingS: Math.max(0, Math.round((this.startedAt + this.maxSessionMs - now) / 1000)),
      idleTimeoutS: Math.round(this.idleMs / 1000),
    };
  }
}
