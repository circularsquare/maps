#!/usr/bin/env node
// T-5152: Local MCP server (JSON-RPC 2.0 over stdio) for outside agent play on trainsworld.
// Wraps safe player actions (`act.*`), player-visible reads (`see.*`), TopBar clock controls,
// and screenshots over a headless Chrome with network guards, lazy core claims, and rate/session limits.
//
// Usage:
//   node trainworld/mcp/server.mjs --url http://localhost:6142/
//   node trainworld/mcp/server.mjs --url https://trainsworld.com/ --max-session-min 30 --max-rpm 60 --cores 2

import { createInterface } from 'node:readline';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const SERVER_INFO = { name: 'trainworld-mcp-play', version: '0.1.0' };
const PROTOCOL_VERSION = '2024-11-05';

export function parseCliArgs(argv) {
  const opts = { allowSaves: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === '--help' || a === '-h') opts.help = true;
    else if (a === '--url') opts.url = argv[++i];
    else if (a === '--max-session-min') opts.maxSessionMin = Number(argv[++i]);
    else if (a === '--idle-min') opts.idleMin = Number(argv[++i]);
    else if (a === '--max-rpm') opts.maxRpm = Number(argv[++i]);
    else if (a === '--cores') opts.cores = Number(argv[++i]);
    else if (a === '--allow-save') opts.allowSaves.push(argv[++i]);
    else throw new Error(`Unknown argument: ${a}`);
  }
  if (process.env.TW_MCP_ALLOW_SAVE) {
    for (const p of process.env.TW_MCP_ALLOW_SAVE.split(',').map((s) => s.trim()).filter(Boolean)) {
      opts.allowSaves.push(p);
    }
  }
  return opts;
}

/**
 * Create a JSON-RPC 2.0 MCP request handler bound to a `session`.
 * Kept pure/async so checks can also drive it in-process without stdio.
 */
export function createMcpHandler(session, { listToolsPayload, executeTool }) {
  return async function handleMessage(msg) {
    if (!msg || typeof msg !== 'object') {
      return { jsonrpc: '2.0', id: null, error: { code: -32600, message: 'Invalid Request' } };
    }
    const { id, method, params } = msg;
    const isNotification = id === undefined;

    if (method === 'notifications/initialized' || method === 'notifications/cancelled') {
      return null;
    }
    if (method === 'initialize') {
      return {
        jsonrpc: '2.0',
        id,
        result: {
          protocolVersion: PROTOCOL_VERSION,
          capabilities: { tools: {} },
          serverInfo: SERVER_INFO,
        },
      };
    }
    if (method === 'ping') {
      return isNotification ? null : { jsonrpc: '2.0', id, result: {} };
    }
    if (method === 'tools/list') {
      return { jsonrpc: '2.0', id, result: listToolsPayload() };
    }
    if (method === 'tools/call') {
      const name = params?.name;
      const args = params?.arguments ?? {};
      if (typeof name !== 'string' || !name) {
        return { jsonrpc: '2.0', id, error: { code: -32602, message: 'tools/call requires params.name' } };
      }
      const result = await executeTool(session, name, args);
      return { jsonrpc: '2.0', id, result };
    }
    if (isNotification) return null;
    return {
      jsonrpc: '2.0',
      id,
      error: { code: -32601, message: `Method not found: ${method}` },
    };
  };
}

async function runStdio(opts) {
  // MCP stdio reserves stdout strictly for newline-delimited JSON-RPC frames.
  // Redirect console.log (used by checks/cores.mjs and checks/lib.mjs) to stderr before importing them.
  console.log = (...args) => console.error(...args);

  const { McpPlaySession } = await import('./session.mjs');
  const { listToolsPayload, executeTool } = await import('./tools.mjs');

  const session = new McpPlaySession(opts);
  const handle = createMcpHandler(session, { listToolsPayload, executeTool });

  const writeFrame = (obj) => {
    process.stdout.write(JSON.stringify(obj) + '\n');
  };

  let closed = false;
  const cleanup = async (code = 0) => {
    if (closed) return;
    closed = true;
    await session.shutdown().catch(() => {});
    process.exit(code);
  };
  for (const sig of ['SIGINT', 'SIGTERM', 'SIGBREAK']) {
    process.on(sig, () => { cleanup(0); });
  }

  const rl = createInterface({ input: process.stdin, crlfDelay: Infinity });
  let chain = Promise.resolve();
  rl.on('line', (line) => {
    const trimmed = line.trim();
    if (!trimmed) return;
    chain = chain.then(async () => {
      let msg;
      try {
        msg = JSON.parse(trimmed);
      } catch {
        writeFrame({ jsonrpc: '2.0', id: null, error: { code: -32700, message: 'Parse error' } });
        return;
      }
      try {
        const resp = await handle(msg);
        if (resp) writeFrame(resp);
      } catch (e) {
        if (msg?.id !== undefined) {
          writeFrame({ jsonrpc: '2.0', id: msg.id, error: { code: -32603, message: String(e?.message ?? e) } });
        } else {
          process.stderr.write(`[trainworld-mcp] unhandled notification error: ${e?.stack ?? e}\n`);
        }
      }
    });
  });

  rl.on('close', () => {
    chain.finally(() => cleanup(0));
  });
}

const isMain = process.argv[1] && resolve(process.argv[1]) === resolve(fileURLToPath(import.meta.url));
if (isMain) {
  let opts;
  try {
    opts = parseCliArgs(process.argv.slice(2));
  } catch (e) {
    process.stderr.write(`${e.message}\n`);
    process.exit(2);
  }
  if (opts.help) {
    process.stderr.write(
      'trainworld-mcp-play: local MCP server (JSON-RPC 2.0 over stdio) for outside agent play\n' +
      'Usage:\n' +
      '  node trainworld/mcp/server.mjs [options]\n' +
      'Options:\n' +
      '  --url <url>               Game URL (default https://trainsworld.com/ or TW_MCP_URL)\n' +
      '  --max-session-min <min>   Session lifetime cap in minutes (default 30)\n' +
      '  --idle-min <min>          Auto-close game after idle minutes (default 15)\n' +
      '  --max-rpm <n>             Max tool calls per minute (default 60)\n' +
      '  --cores <n>               CPU cores to claim from ledger (default 3; TW_NOPIN=1 outside maps repo)\n' +
      '  --allow-save <file.save>  Allow loading a specific .save file (repeatable)\n',
    );
    process.exit(0);
  }
  runStdio(opts).catch((e) => {
    process.stderr.write(`[trainworld-mcp] fatal: ${e?.stack ?? e}\n`);
    process.exit(1);
  });
}
