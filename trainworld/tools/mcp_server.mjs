#!/usr/bin/env node
// T-5134: Thin local MCP server (JSON-RPC 2.0 over stdio) for trainsworld's semantic JSON bridge
// (`window.trainsworld.bridge`). Zero external dependencies; usable by both player MCP clients
// (Claude Desktop, Cursor, Claude Code) via Chrome DevTools Protocol (`--cdp`) and our own checks
// via an open `play.mjs` session (`--play-port` or auto-discovered).
//
// Usage:
//   node trainworld/tools/mcp_server.mjs --cdp http://127.0.0.1:9222
//   node trainworld/tools/mcp_server.mjs --play-port 6186
//   node trainworld/tools/mcp_server.mjs                   # auto-detects single play.mjs game, else CDP :9222

import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';

export const SERVER_INFO = { name: 'trainsworld-mcp', version: '0.1.0' };
const SUPPORTED_PROTOCOL = '2024-11-05';
const PLAY_DIR = join(tmpdir(), 'tw-play');

/** Phase 1 MCP tool definitions, mapped 1:1 to `window.trainsworld.bridge` methods. */
export const TOOLS = [
  {
    name: 'get_status',
    bridgeMethod: 'status',
    description: 'Get current trainsworld game status: ready state, mode, cash, clock, network counts, and demand solve status.',
    inputSchema: { type: 'object', properties: {}, additionalProperties: false },
  },
  {
    name: 'list_stations',
    bridgeMethod: 'listStations',
    description: 'List stations (and optionally bus stops) with coordinates, complex membership, serving lines, and daily boardings.',
    inputSchema: {
      type: 'object',
      properties: {
        lineId: { type: 'string', description: 'Filter to stations served by this line id (in stop order).' },
        complexId: { type: 'string', description: 'Filter to stations in this complexId (e.g. "c:0").' },
        search: { type: 'string', description: 'Case-insensitive substring match against station or complex name.' },
        near: {
          type: 'array',
          items: { type: 'number' },
          minItems: 2,
          maxItems: 2,
          description: '[lng, lat] point to sort results by distance (adds distanceM).',
        },
        builtOnly: { type: 'boolean', description: 'Only include constructed stations.' },
        includeBusStops: { type: 'boolean', description: 'Include plain bus stops (default false).' },
        limit: { type: 'integer', minimum: 1, description: 'Maximum number of stations to return.' },
        offset: { type: 'integer', minimum: 0, description: 'Number of stations to skip for pagination.' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'list_lines',
    bridgeMethod: 'listLines',
    description: 'List transit lines with mode, status, stop list, train counts, TPH, riders per day, and latest crowding summary.',
    inputSchema: {
      type: 'object',
      properties: {
        kind: { type: 'string', enum: ['rail', 'hsr', 'tram', 'bus', 'ferry'], description: 'Filter by line mode.' },
        status: { type: 'string', enum: ['running', 'planned', 'broken'], description: 'Filter by line status.' },
        search: { type: 'string', description: 'Case-insensitive substring match against line name or bullet letter.' },
        groupId: { type: 'integer', description: 'Filter to lines in this group id.' },
        includeStops: { type: 'boolean', description: 'Include stop list per line (default true).' },
        limit: { type: 'integer', minimum: 1, description: 'Maximum number of lines to return.' },
        offset: { type: 'integer', minimum: 0, description: 'Number of lines to skip for pagination.' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'get_crowding',
    bridgeMethod: 'getCrowding',
    description: 'Read crowding across all running lines (omit lineId) or detailed per-period, per-stretch, and 24-hour crowding for one line.',
    inputSchema: {
      type: 'object',
      properties: {
        lineId: { type: 'string', description: 'Line id for detailed per-period/per-stretch crowding; omit for summary of all lines.' },
        day: { type: 'string', enum: ['weekday', 'saturday', 'sunday'], description: 'Kind of day (defaults to current line day).' },
        minLoad: { type: 'number', minimum: 0, description: 'Minimum crowdLoad (share of rated capacity, e.g. 1.0 = 100%) for summary mode.' },
        limit: { type: 'integer', minimum: 1, description: 'Maximum number of lines in summary mode (default 50).' },
      },
      additionalProperties: false,
    },
  },
  {
    name: 'get_timetable',
    bridgeMethod: 'getTimetable',
    description: 'Read a line schedule (rows, headways, trains, weekend service, stop offsets) plus station departures or scheduled trips.',
    inputSchema: {
      type: 'object',
      properties: {
        lineId: { type: 'string', description: 'Line id (required).' },
        stationId: { type: 'string', description: 'Optional station id to return departures from that specific station.' },
        day: { type: 'string', enum: ['weekday', 'saturday', 'sunday'], description: 'Kind of day (defaults to current line day).' },
        fromHour: { type: 'number', minimum: 0, maximum: 24, description: 'Start local hour (0-24, default 0).' },
        toHour: { type: 'number', minimum: 0, maximum: 24, description: 'End local hour (0-24, default 24).' },
        includeDepartures: { type: 'boolean', description: 'Include scheduled trip list when stationId is omitted (default true).' },
        limit: { type: 'integer', minimum: 1, description: 'Maximum departures/trips returned (default 120).' },
      },
      required: ['lineId'],
      additionalProperties: false,
    },
  },
  {
    name: 'rename_stations',
    bridgeMethod: 'renameStations',
    description: 'Bulk rename one or more stations in a single undoable edit (ideal for translating or tidying station names).',
    inputSchema: {
      type: 'object',
      properties: {
        renames: {
          type: 'array',
          minItems: 1,
          items: {
            type: 'object',
            properties: {
              id: { type: 'string', description: 'Station id from list_stations.' },
              name: { type: 'string', description: 'New non-empty station name.' },
              complex: { type: 'boolean', description: 'If true, explicitly rename the station complex instead of the station.' },
            },
            required: ['id', 'name'],
            additionalProperties: false,
          },
        },
      },
      required: ['renames'],
      additionalProperties: false,
    },
  },
  {
    name: 'rename_lines',
    bridgeMethod: 'renameLines',
    description: 'Bulk update line names, bullet letters, and/or hex colours (#rrggbb).',
    inputSchema: {
      type: 'object',
      properties: {
        renames: {
          type: 'array',
          minItems: 1,
          items: {
            type: 'object',
            properties: {
              id: { type: 'string', description: 'Line id from list_lines.' },
              name: { type: 'string', description: 'New line name.' },
              letter: { type: 'string', description: 'New bullet symbol (1-2 chars, or "" to clear).' },
              colour: { type: 'string', description: 'New hex colour (#rrggbb).' },
            },
            required: ['id'],
            additionalProperties: false,
          },
        },
      },
      required: ['renames'],
      additionalProperties: false,
    },
  },
  {
    name: 'rename_groups',
    bridgeMethod: 'renameGroups',
    description: 'Bulk rename line groups.',
    inputSchema: {
      type: 'object',
      properties: {
        renames: {
          type: 'array',
          minItems: 1,
          items: {
            type: 'object',
            properties: {
              group: { type: 'integer', minimum: 1, description: 'Group id from list_lines.' },
              name: { type: 'string', description: 'New group name ("" resets to oldest line name).' },
            },
            required: ['group', 'name'],
            additionalProperties: false,
          },
        },
      },
      required: ['renames'],
      additionalProperties: false,
    },
  },
];

const TOOL_BY_NAME = new Map(TOOLS.map((t) => [t.name, t]));

/** Build the in-page JS expression invoking a bridge method safely. */
function bridgeExpr(method, arg) {
  const m = JSON.stringify(method);
  const a = arg === undefined ? '' : JSON.stringify(arg);
  return `(() => { const b = window.trainsworld?.bridge; if (!b) throw new Error("trainsworld bridge not available on this page"); if (typeof b[${m}] !== "function") throw new Error("Unknown bridge method: " + ${m}); return b[${m}](${a}); })()`;
}

// ---- Transport 1: play.mjs control server ----

function alive(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch (e) {
    return e?.code === 'EPERM';
  }
}

function readPlayStates() {
  if (!existsSync(PLAY_DIR)) return [];
  const out = [];
  for (const f of readdirSync(PLAY_DIR)) {
    if (!/^\d+\.json$/.test(f)) continue;
    try {
      const s = JSON.parse(readFileSync(join(PLAY_DIR, f), 'utf8'));
      if (s?.ctl && s?.token && alive(s.pid)) out.push(s);
    } catch {}
  }
  return out;
}

export function createPlayTransport({ port = null, timeoutS = 30 } = {}) {
  const resolveState = () => {
    const all = readPlayStates();
    if (port !== null) {
      const s = all.find((x) => Number(x.port) === Number(port));
      if (!s) throw new Error(`No open play.mjs game found on port ${port}`);
      return s;
    }
    if (all.length === 1) return all[0];
    if (!all.length) throw new Error('No open play.mjs game found; start one or pass --cdp <url>');
    throw new Error(`Multiple play.mjs games open (${all.map((x) => x.port).join(', ')}); pass --play-port <port>`);
  };

  return {
    kind: 'play',
    async invoke(method, arg) {
      const s = resolveState();
      const ctl = new AbortController();
      const timer = setTimeout(() => ctl.abort(), (timeoutS + 5) * 1000);
      try {
        const res = await fetch(`http://127.0.0.1:${s.ctl}/sim`, {
          method: 'POST',
          headers: { 'x-token': s.token, 'content-type': 'application/json' },
          body: JSON.stringify({ read: bridgeExpr(method, arg), timeout: timeoutS }),
          signal: ctl.signal,
        });
        const data = await res.json();
        if (!data.ok) throw new Error(data.error || 'play.mjs call failed');
        return data.result;
      } finally {
        clearTimeout(timer);
      }
    },
    close() {},
  };
}

// ---- Transport 2: Chrome DevTools Protocol ----

export function createCdpTransport({ url = 'http://127.0.0.1:9222', timeoutMs = 30000 } = {}) {
  const base = url.replace(/\/+$/, '');
  let ws = null;
  let nextId = 1;
  const pending = new Map();

  function dropSocket(err) {
    if (ws) {
      try { ws.close(); } catch {}
      ws = null;
    }
    for (const p of pending.values()) p.reject(err);
    pending.clear();
  }

  async function findTarget() {
    const res = await fetch(`${base}/json/list`, { signal: AbortSignal.timeout(5000) });
    if (!res.ok) throw new Error(`CDP target list failed (${res.status}) at ${base}`);
    const targets = await res.json();
    const pages = targets.filter((t) => t.type === 'page' && t.webSocketDebuggerUrl);
    if (!pages.length) throw new Error(`No browser tabs found at ${base}`);
    const scored = pages.find((t) => /trainsworld|trainworld/i.test(`${t.title ?? ''} ${t.url ?? ''}`)) ?? pages[0];
    return scored.webSocketDebuggerUrl;
  }

  async function ensureSocket() {
    if (ws && ws.readyState === 1) return ws;
    if (typeof globalThis.WebSocket !== 'function') {
      throw new Error('Node.js 22+ built-in WebSocket is required for --cdp transport');
    }
    const wsUrl = await findTarget();
    await new Promise((resolveOpen, rejectOpen) => {
      const sock = new globalThis.WebSocket(wsUrl);
      const timer = setTimeout(() => {
        try { sock.close(); } catch {}
        rejectOpen(new Error(`Timed out connecting to CDP WebSocket ${wsUrl}`));
      }, 5000);
      sock.addEventListener('open', () => {
        clearTimeout(timer);
        ws = sock;
        resolveOpen();
      });
      sock.addEventListener('message', (ev) => {
        try {
          const msg = JSON.parse(String(ev.data));
          if (msg.id && pending.has(msg.id)) {
            const p = pending.get(msg.id);
            pending.delete(msg.id);
            if (msg.error) p.reject(new Error(msg.error.message || 'CDP error'));
            else p.resolve(msg.result);
          }
        } catch {}
      });
      sock.addEventListener('close', () => dropSocket(new Error('CDP connection closed')));
      sock.addEventListener('error', () => {
        clearTimeout(timer);
        rejectOpen(new Error(`CDP WebSocket error on ${wsUrl}`));
      });
    });
    return ws;
  }

  async function cdpSend(method, params) {
    const sock = await ensureSocket();
    const id = nextId++;
    return new Promise((resolveCall, rejectCall) => {
      const timer = setTimeout(() => {
        pending.delete(id);
        rejectCall(new Error(`CDP ${method} timed out`));
      }, timeoutMs);
      pending.set(id, {
        resolve: (v) => { clearTimeout(timer); resolveCall(v); },
        reject: (e) => { clearTimeout(timer); rejectCall(e); },
      });
      sock.send(JSON.stringify({ id, method, params }));
    });
  }

  return {
    kind: 'cdp',
    async invoke(method, arg) {
      const result = await cdpSend('Runtime.evaluate', {
        expression: bridgeExpr(method, arg),
        awaitPromise: true,
        returnByValue: true,
      });
      if (result?.exceptionDetails) {
        const desc = result.exceptionDetails.exception?.description || result.exceptionDetails.text || 'Page evaluation failed';
        throw new Error(desc.split('\n')[0]);
      }
      return result?.result?.value;
    },
    close() {
      dropSocket(new Error('transport closed'));
    },
  };
}

export function createTransport({ playPort = null, cdpUrl = null } = {}) {
  if (playPort !== null && playPort !== undefined) return createPlayTransport({ port: playPort });
  if (cdpUrl) return createCdpTransport({ url: cdpUrl });
  const open = readPlayStates();
  if (open.length === 1) return createPlayTransport({ port: open[0].port });
  return createCdpTransport({ url: 'http://127.0.0.1:9222' });
}

// ---- MCP JSON-RPC 2.0 handler ----

export function createMcpHandler(invoke) {
  return async function handleMessage(msg) {
    if (!msg || typeof msg !== 'object') {
      return { jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } };
    }
    const { id, method, params } = msg;
    // Notifications have no id and expect no reply.
    if (id === undefined || id === null) {
      return null;
    }

    if (method === 'initialize') {
      const protocolVersion = typeof params?.protocolVersion === 'string' ? params.protocolVersion : SUPPORTED_PROTOCOL;
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion,
          capabilities: { tools: {} },
          serverInfo: SERVER_INFO,
        },
      };
    }

    if (method === 'ping') {
      return { jsonrpc: '2.0', id, result: {} };
    }

    if (method === 'tools/list') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          tools: TOOLS.map(({ name, description, inputSchema }) => ({ name, description, inputSchema })),
        },
      };
    }

    if (method === 'tools/call') {
      const toolName = params?.name;
      const tool = TOOL_BY_NAME.get(toolName);
      if (!tool) {
        return { jsonrpc: '2.0', id, error: { code: -32602, message: `Unknown tool: ${toolName}` } };
      }
      try {
        const args = params?.arguments && typeof params.arguments === 'object' ? params.arguments : undefined;
        const value = await invoke(tool.bridgeMethod, args);
        return {
          jsonrpc: '2.0',
          id,
          result: {
            content: [{ type: 'text', text: JSON.stringify(value, null, 2) }],
          },
        };
      } catch (e) {
        return {
          jsonrpc: '2.0',
          id,
          result: {
            isError: true,
            content: [{ type: 'text', text: String(e?.message ?? e) }],
          },
        };
      }
    }

    return { jsonrpc: '2.0', id, error: { code: -32601, message: `Method not found: ${method}` } };
  };
}

// ---- CLI / stdio entry point ----

function parseCli(argv) {
  const opt = { playPort: process.env.TW_PLAY_PORT ? Number(process.env.TW_PLAY_PORT) : null, cdpUrl: process.env.TW_CDP_URL || null, help: false };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--help' || a === '-h') opt.help = true;
    else if (a === '--play-port') opt.playPort = Number(argv[++i]);
    else if (a === '--cdp') opt.cdpUrl = argv[++i];
  }
  return opt;
}

if (process.argv[1] && resolve(fileURLToPath(import.meta.url)) === resolve(process.argv[1])) {
  const opt = parseCli(process.argv.slice(2));
  if (opt.help) {
    process.stderr.write(
      'trainsworld-mcp: local MCP server (JSON-RPC 2.0 over stdio) for window.trainsworld.bridge\n' +
      '  --cdp <url>          Connect to Chrome DevTools Protocol (e.g. http://127.0.0.1:9222)\n' +
      '  --play-port <port>   Connect to an open trainworld/checks/play.mjs session\n',
    );
    process.exit(0);
  }
  const transport = createTransport(opt);
  const handle = createMcpHandler((m, a) => transport.invoke(m, a));
  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  rl.on('line', async (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    let msg;
    try {
      msg = JSON.parse(trimmed);
    } catch {
      process.stdout.write(JSON.stringify({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } }) + '\n');
      return;
    }
    try {
      const reply = await handle(msg);
      if (reply) process.stdout.write(JSON.stringify(reply) + '\n');
    } catch (e) {
      process.stderr.write(`mcp_server error: ${e?.stack ?? e}\n`);
    }
  });
  rl.on('close', () => {
    transport.close();
    process.exit(0);
  });
}
