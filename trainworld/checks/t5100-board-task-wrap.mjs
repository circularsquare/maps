// T-5100: twboard task cards keep task IDs on one line and truncate long agent names with ellipsis.
// Runs trainworld/board/build.py into a temp file, serves trainworld/board/ locally, and verifies
// card header layout in headless Chrome at normal and narrow (150px column) widths.
import http from 'node:http';
import { spawnSync } from 'node:child_process';
import { existsSync, mkdirSync, readFileSync, rmSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { ARTIFACTS, MAPS, launchChrome, collectErrors } from './lib.mjs';

const BOARD_DIR = fileURLToPath(new URL('../board/', import.meta.url));
const BUILD_PY = join(BOARD_DIR, 'build.py');
const VENV_PY = join(MAPS, 'venv', 'Scripts', 'python.exe');
const PYTHON = existsSync(VENV_PY) ? VENV_PY : 'python';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

let fails = 0;
const check = (ok, msg) => {
  console.log(`${ok ? 'PASS' : 'FAIL'}  ${msg}`);
  if (!ok) fails++;
};

// 1. Verify trainworld/board/build.py produces valid JSON into a temp file.
const tmp = mkdtempSync(join(tmpdir(), 'tw-board-t5100-'));
const builtPath = join(tmp, 'data.json');
const build = spawnSync(PYTHON, [BUILD_PY, '--out', builtPath], {
  cwd: MAPS,
  encoding: 'utf8',
  windowsHide: true,
});
check(build.status === 0, `build.py exited ${build.status}${build.stderr ? `: ${build.stderr.trim().slice(0, 160)}` : ''}`);

let built = null;
if (existsSync(builtPath)) {
  built = JSON.parse(readFileSync(builtPath, 'utf8'));
  check(
    built && typeof built.tasks === 'object' && Array.isArray(built.lines) && Array.isArray(built.columns),
    `build.py JSON valid (${Object.keys(built.tasks || {}).length} tasks, ${(built.lines || []).length} lines)`
  );
} else {
  check(false, 'build.py did not write data.json');
}

// 2. Inject synthetic edge-case cards (including the exact ones from 20261130-153910-584e.png)
// into a copy served by an ephemeral local HTTP server.
const data = structuredClone(built || { columns: [], areas: [], lines: [], tasks: {}, upnext: [], live: { agents: [] } });
const testLine = data.lines[0]?.slug || 'track-rework';
if (!data.lines.length) {
  data.lines.push({ slug: testLine, name: 'Track rework', area: 'track', status: 'ready', open: 5, tasks: [] });
}
const synth = [
  { id: 'T-9901', pri: 'P1', status: 'progress', agent: 'flying-split', text: 'The flying split', line: testLine },
  { id: 'T-9902', pri: 'P2', status: 'progress', agent: 'track-spacing-fix', text: 'Space between parallel tracks', line: testLine },
  { id: 'T-9903', pri: 'P3', status: 'progress', agent: 'select-single-double', text: "Select bar's Single and Double on wider track", line: testLine },
  { id: 'T-9904', pri: 'P1', status: 'progress', agent: 'extremely-long-agent-name-that-must-truncate-cleanly', text: 'Very long agent name stress test', line: testLine },
  { id: 'T-9905', pri: null, status: 'progress', agent: 'select-single-double', text: 'No priority with long agent', line: testLine },
  { id: 'T-9906', pri: 'P1', status: 'ready', agent: null, text: 'Up next card without agent', line: testLine },
];
for (const t of synth) data.tasks[t.id] = t;
data.upnext = ['T-9906', ...(data.upnext || []).filter((id) => id !== 'T-9906')];

const dataJson = JSON.stringify(data);
const server = http.createServer((req, res) => {
  const urlPath = (req.url || '/').split('?')[0];
  if (urlPath === '/data.json') {
    res.writeHead(200, { 'Content-Type': MIME['.json'] });
    res.end(dataJson);
    return;
  }
  if (urlPath === '/requests.json' || urlPath === '/history.json' || urlPath === '/archive.json') {
    res.writeHead(200, { 'Content-Type': MIME['.json'] });
    res.end('{}');
    return;
  }
  if (urlPath === '/_inbox' || urlPath === '/_pad' || urlPath === '/_changelog' || urlPath === '/_roadmap' || urlPath === '/_run/rebuild') {
    res.writeHead(200, { 'Content-Type': MIME['.json'] });
    const body = urlPath === '/_inbox' ? '{"pending":[]}'
      : urlPath === '/_pad' ? '{"text":"","mine":null}'
      : urlPath === '/_changelog' ? '{"items":[],"rev":0}'
      : urlPath === '/_run/rebuild' ? '{"running":false}'
      : '{"cols":[],"rev":0}';
    res.end(body);
    return;
  }
  const rel = urlPath === '/' ? 'index.html' : urlPath.replace(/^\/+/, '');
  const full = join(BOARD_DIR, rel);
  if (!full.startsWith(BOARD_DIR) || !existsSync(full)) {
    console.log(`404   ${urlPath}`);
    res.writeHead(404);
    res.end();
    return;
  }
  const ext = rel.slice(rel.lastIndexOf('.'));
  res.writeHead(200, { 'Content-Type': MIME[ext] || 'application/octet-stream' });
  res.end(readFileSync(full));
});

await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
const { port } = server.address();
const baseUrl = `http://127.0.0.1:${port}/`;

let browser = null;
try {
  browser = await launchChrome({ prefix: 'tw-board-t5100-', size: [1200, 900], colorScheme: 'dark' });
  const page = browser.ctx.pages()[0] || await browser.ctx.newPage();
  const errors = [];
  collectErrors(page, errors, /_inbox|favicon/);

  await page.goto(baseUrl, { waitUntil: 'networkidle' });
  await page.waitForSelector('.card.task[data-task="T-9903"]');

  for (const width of [1200, 1440]) {
    await page.setViewportSize({ width, height: 900 });
    await page.waitForTimeout(100);

    const report = await page.evaluate(() => {
      const cards = [...document.querySelectorAll('.card.task')];
      return cards.map((card) => {
        const id = card.dataset.task;
        const row = card.querySelector('.row');
        const name = card.querySelector('.name');
        const agent = card.querySelector('.agent');
        const pri = card.querySelector('.pri');
        const range = document.createRange();
        range.selectNodeContents(name);
        const nameLines = range.getClientRects().length;
        const cr = card.getBoundingClientRect();
        const rr = row.getBoundingClientRect();
        const nr = name.getBoundingClientRect();
        const pr = pri ? pri.getBoundingClientRect() : null;
        const ar = agent ? agent.getBoundingClientRect() : null;
        const acs = agent ? getComputedStyle(agent) : null;
        return {
          id,
          cardW: Math.round(cr.width),
          rowW: Math.round(rr.width),
          nameLines,
          nameClipped: name.scrollWidth > name.clientWidth + 1,
          nameW: Math.round(nr.width),
          nameH: Math.round(nr.height),
          agentText: agent?.textContent || null,
          agentTitle: agent?.getAttribute('title') || null,
          agentTruncated: agent ? agent.scrollWidth > agent.clientWidth + 1 : false,
          agentEllipsis: acs ? (acs.textOverflow === 'ellipsis' && acs.overflowX === 'hidden' && acs.whiteSpace === 'nowrap') : null,
          agentOverlapsName: ar ? ar.left < nr.right - 0.5 : false,
          agentOverlapsPri: ar && pr ? ar.right > pr.left + 0.5 : false,
          priOverlapsName: pr ? pr.left < nr.right - 0.5 : false,
          priRightAligned: pr ? Math.abs(rr.right - pr.right) <= 1.5 : true,
          priSameRow: pr ? Math.abs((nr.top + nr.bottom) / 2 - (pr.top + pr.bottom) / 2) <= 4 : true,
          priInsideCard: pr ? pr.right <= cr.right + 1 : true,
        };
      });
    });

    const wrapped = report.filter((r) => r.nameLines !== 1 || r.nameClipped);
    check(wrapped.length === 0, `${width}px: all ${report.length} task card IDs stay on 1 line unclipped${wrapped.length ? ` (${wrapped.map((w) => `${w.id}:${w.nameLines}L`).join(', ')})` : ''}`);

    const badAgent = report.filter((r) => r.agentText && (!r.agentEllipsis || r.agentTitle !== r.agentText || r.agentOverlapsName || r.agentOverlapsPri));
    check(badAgent.length === 0, `${width}px: all agent labels use ellipsis, title attr, and never overlap ID/priority${badAgent.length ? ` (${badAgent.map((b) => b.id).join(', ')})` : ''}`);

    const longCard = report.find((r) => r.id === 'T-9904');
    check(Boolean(longCard && longCard.agentTruncated), `${width}px: very long agent name (T-9904) truncates cleanly (cardW=${longCard?.cardW})`);

    const badPri = report.filter((r) => r.priOverlapsName || !r.priRightAligned || !r.priSameRow || !r.priInsideCard);
    check(badPri.length === 0, `${width}px: priority badges align right on same row inside card${badPri.length ? ` (${badPri.map((b) => b.id).join(', ')})` : ''}`);

    if (width === 1200) {
      const outDir = join(ARTIFACTS, 'board');
      mkdirSync(outDir, { recursive: true });
      const shot = join(outDir, 't5100-after.png');
      const box = await page.evaluate(() => {
        const c1 = document.querySelector('.card.task[data-task="T-9901"]');
        const c2 = document.querySelector('.card.task[data-task="T-9906"]');
        if (!c1 || !c2) return null;
        const r1 = c1.getBoundingClientRect();
        const r2 = c2.getBoundingClientRect();
        return {
          x: Math.max(0, Math.floor(Math.min(r1.left, r2.left) - 16)),
          y: Math.max(0, Math.floor(Math.min(r1.top, r2.top) - 48)),
          width: Math.ceil(Math.max(r1.right, r2.right) - Math.min(r1.left, r2.left) + 32),
          height: Math.min(600, Math.ceil(Math.max(r1.bottom, r2.bottom) - Math.min(r1.top, r2.top) + 380)),
        };
      });
      await page.screenshot({ path: shot, ...(box ? { clip: box } : {}) });
      console.log(`SHOT  ${shot}`);
    }
  }

  check(errors.length === 0, `no page/console errors${errors.length ? `: ${errors.join('; ')}` : ''}`);
} finally {
  if (browser) await browser.close();
  server.close();
  rmSync(tmp, { recursive: true, force: true });
}

if (fails) process.exit(1);
