// T-5152: End-to-end verification of the local MCP server (trainworld/mcp/server.mjs):
// unit checks on security/rate guards, stdio JSON-RPC protocol + tool listing, and a live NYC play session.
// Usage: node trainworld/checks/t5152-mcp-play.mjs --port 6142

import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import {
  assertLngLat,
  assertSafeControl,
  assertSafeTab,
  blockedRequestReason,
  resolveAllowedSave,
  SessionLimiter,
} from '../mcp/guards.mjs';

const SERVER = fileURLToPath(new URL('../mcp/server.mjs', import.meta.url));
const portIdx = process.argv.indexOf('--port');
const PORT = portIdx >= 0 ? Number(process.argv[portIdx + 1]) : 6142;
const GAME_URL = `http://localhost:${PORT}/`;

let passed = 0, failed = 0;
function check(name, ok, detail = '') {
  if (ok) { passed++; console.log(`PASS  ${name}${detail ? ` (${detail})` : ''}`); }
  else { failed++; console.error(`FAIL  ${name}${detail ? `: ${detail}` : ''}`); }
}

function throws(fn) {
  try { fn(); return false; } catch { return true; }
}

// ---- 1. Guard unit checks ----
check('blocks POST requests', !!blockedRequestReason('http://localhost:6142/api', 'POST'));
check('blocks market.anita.garden', !!blockedRequestReason('https://market.anita.garden/noritetsu/config', 'GET'));
check('blocks local shonei :8083', !!blockedRequestReason('http://127.0.0.1:8083/trainworld/me', 'GET'));
check('blocks accounts.google.com', !!blockedRequestReason('https://accounts.google.com/gsi/client', 'GET'));
check('blocks /noritetsu/ path', !!blockedRequestReason('https://trainsworld.com/noritetsu/login', 'GET'));
check('blocks /trainworld/feedback', !!blockedRequestReason('https://trainsworld.com/trainworld/feedback', 'GET'));
check('allows game GET', blockedRequestReason('http://localhost:6142/packs/nyc.pack', 'GET') === null);
check('allows safe tabs, blocks saves', assertSafeTab('build') === 'build' && throws(() => assertSafeTab('saves')));
check('blocks sign-in / feedback controls', throws(() => assertSafeControl('Sign in')) && throws(() => assertSafeControl('Open a file')) && throws(() => assertSafeControl('Construct', 'body')));
check('rejects internal edge aim object', throws(() => assertLngLat({ edge: 1, slot: 0 })));
check('rejects non-allowlisted save', throws(() => resolveAllowedSave('C:/Windows/win.ini', [])));

const lim = new SessionLimiter({ maxRpm: 3, maxSessionMin: 10, idleMin: 5 });
lim.checkAndRecord(1000);
lim.checkAndRecord(2000);
lim.checkAndRecord(3000);
check('rate limiter blocks 4th call in 1 min', throws(() => lim.checkAndRecord(4000)));
check('rate limiter allows after window slides', !throws(() => lim.checkAndRecord(62000)));

// ---- 2. Live stdio MCP server ----
const child = spawn(process.execPath, [SERVER, '--url', GAME_URL, '--max-rpm', '120', '--cores', '2'], {
  stdio: ['pipe', 'pipe', 'pipe'],
  windowsHide: true,
});

const stderrLines = [];
child.stderr.on('data', (d) => stderrLines.push(String(d)));

let nonJsonStdout = 0;
let nextId = 1;
const pending = new Map();
const rl = createInterface({ input: child.stdout });
rl.on('line', (line) => {
  if (!line.trim()) return;
  let msg;
  try { msg = JSON.parse(line); } catch { nonJsonStdout++; console.error('NON-JSON STDOUT:', line); return; }
  const waiter = pending.get(msg.id);
  if (waiter) { pending.delete(msg.id); waiter(msg); }
});

function rpc(method, params = {}, timeoutMs = 120_000) {
  const id = nextId++;
  return new Promise((resolve, reject) => {
    const timer = setTimeout(() => { pending.delete(id); reject(new Error(`RPC timeout: ${method}`)); }, timeoutMs);
    pending.set(id, (msg) => { clearTimeout(timer); resolve(msg); });
    child.stdin.write(JSON.stringify({ jsonrpc: '2.0', id, method, params }) + '\n');
  });
}

async function callTool(name, args = {}, timeoutMs = 120_000) {
  const resp = await rpc('tools/call', { name, arguments: args }, timeoutMs);
  if (resp.error) throw new Error(`JSON-RPC error: ${resp.error.message}`);
  const textBlock = resp.result.content.find((c) => c.type === 'text');
  const imageBlock = resp.result.content.find((c) => c.type === 'image');
  return {
    isError: !!resp.result.isError,
    data: textBlock ? JSON.parse(textBlock.text) : null,
    image: imageBlock ?? null,
  };
}

try {
  const init = await rpc('initialize', { protocolVersion: '2024-11-05', capabilities: {}, clientInfo: { name: 't5152-check', version: '1.0' } });
  check('initialize handshake', init.result?.serverInfo?.name === 'trainworld-mcp-play' && !!init.result?.capabilities?.tools);
  child.stdin.write(JSON.stringify({ jsonrpc: '2.0', method: 'notifications/initialized' }) + '\n');

  const ping = await rpc('ping');
  check('ping', ping.result && typeof ping.result === 'object');

  const listed = await rpc('tools/list');
  const tools = listed.result?.tools ?? [];
  const names = new Set(tools.map((t) => t.name));
  const required = ['list_cities', 'new_game', 'camera', 'pick_tool', 'draw_track', 'place_station', 'construct', 'new_line', 'set_trains', 'clock', 'wait_days', 'read_panel', 'read_line', 'read_money', 'read_status', 'screenshot', 'pick_track', 'draw_crossover', 'add_waypoint', 'platform_edge', 'station_upgrade'];
  const missing = required.filter((r) => !names.has(r));
  const forbidden = [...names].filter((n) => /state|eval|exec|sim|bridge|import/i.test(n));
  check('tools/list complete & safe', missing.length === 0 && forbidden.length === 0, `${tools.length} tools, missing=${missing.length}, forbidden=${forbidden.length}`);

  const cities = await callTool('list_cities', { search: 'new york', limit: 5 });
  check('list_cities finds nyc', !cities.isError && cities.data?.cities?.some((c) => c.id === 'nyc'), `total=${cities.data?.total}`);

  const badSave = await callTool('new_game', { save: 'C:/Windows/win.ini' });
  check('new_game blocks non-allowlisted save', badSave.isError && /allow-save/i.test(badSave.data?.error ?? ''));

  const opened = await callTool('new_game', { city: 'nyc', mode: 'sandbox', paused: true });
  check('new_game opens NYC sandbox', !opened.isError && opened.data?.ok === true && opened.data?.clock?.running === false, `loadMs=${opened.data?.loadMs}`);

  const blockedTab = await callTool('open_tab', { tab: 'saves' });
  check('open_tab blocks saves', blockedTab.isError);

  const blockedClick = await callTool('click', { name: 'Sign in' });
  check('click blocks Sign in', blockedClick.isError);

  const cam = await callTool('camera', { lngLat: [-73.99, 40.75], zoom: 15 });
  check('camera moves', !cam.isError && cam.data?.ok === true);

  const tool = await callTool('pick_tool', { name: 'track', type: 'regular', tracks: 2, snap: { real: false } });
  check('pick_tool selects double regular track', !tool.isError && tool.data?.toolbar?.tool === 'Track' && tool.data?.toolbar?.pressed?.['Double track'] === true, tool.data?.error ?? '');

  const track = await callTool('draw_track', { points: [[-73.998, 40.75], [-73.982, 40.75]] });
  const seg0 = track.data?.segments?.[0];
  check('draw_track places segment without leaking internal edges', !track.isError && track.data?.ok === true && seg0?.ok === true && !('edges' in seg0), `addedPieces=${seg0?.addedPieces}`);

  const st1 = await callTool('place_station', { point: [-73.998, 40.75] });
  const st2 = await callTool('place_station', { point: [-73.982, 40.75] });
  check('place_station places 2 stations', !st1.isError && st1.data?.ok && !st2.isError && st2.data?.ok, `${st1.data?.name} -> ${st2.data?.name}`);

  const built = await callTool('construct');
  check('construct completes', !built.isError && built.data?.ok === true);

  const line = await callTool('new_line', { stops: [[-73.998, 40.75], [-73.982, 40.75]], name: 'MCP Test', zoom: 15 });
  check('new_line creates MCP Test', !line.isError && line.data?.ok === true && line.data?.name === 'MCP Test', `stops=${line.data?.stopsCount}`);

  const trains = await callTool('set_trains', { levels: [3, 2, 2] });
  check('set_trains updates schedule', !trains.isError && trains.data?.line?.schedule?.length >= 3);

  const status = await callTool('read_status');
  check('read_status returns clock, money, limits', !status.isError && !!status.data?.clock && !!status.data?.money && !!status.data?.limits);

  const demand = await callTool('wait_demand', { timeout_s: 60 });
  check('wait_demand finishes', !demand.isError && demand.data?.ok === true, demand.data?.error ?? '');

  const playClk = await callTool('clock', { action: 'play', speed: 16 });
  check('clock starts and steps speed', !playClk.isError && playClk.data?.clock?.running === true, `speed=${playClk.data?.clock?.speed}`);

  const waited = await callTool('wait_days', { days: 0.05, timeout_s: 45 });
  check('wait_days advances in-game time', !waited.isError && waited.data?.ok === true && waited.data?.daysWaited >= 0.04, waited.isError ? waited.data?.error : `daysWaited=${waited.data?.daysWaited}`);

  const pauseClk = await callTool('clock', { action: 'pause' });
  check('clock pauses', !pauseClk.isError && pauseClk.data?.clock?.running === false);

  const shot = await callTool('screenshot', { region: 'panel' });
  check('screenshot returns PNG image block', !shot.isError && shot.image?.mimeType === 'image/png' && shot.image?.data?.startsWith('iVBORw0KGgo'), `bytes=${shot.data?.bytes}`);

  const closed = await callTool('close_game');
  check('close_game closes cleanly', !closed.isError && closed.data?.closed === true);

  check('stdout remained 100% pure JSON-RPC', nonJsonStdout === 0, `nonJsonStdout=${nonJsonStdout}`);
} finally {
  child.stdin.end();
  const exitCode = await new Promise((resolve) => {
    const t = setTimeout(() => { try { child.kill(); } catch {} resolve(-1); }, 10_000);
    child.on('close', (code) => { clearTimeout(t); resolve(code); });
  });
  check('MCP server exits cleanly on EOF', exitCode === 0, `code=${exitCode}`);
}

console.log(`\nSummary: ${passed} PASS, ${failed} FAIL`);
if (failed > 0) {
  if (stderrLines.length) console.error('Server stderr:\n' + stderrLines.join('').slice(-1500));
  process.exit(1);
}
