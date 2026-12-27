// Runs vite-node on the given app test files (or all app/src/**/*.test.ts), one at a time,
// stopping a file's process tree on timeout (default 3 min), exit, signal, or parent loss.
import { spawn, spawnSync } from 'node:child_process';
import { readdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const appDir = fileURLToPath(new URL('../app', import.meta.url));
const cli = path.join(appDir, 'node_modules', 'vite-node', 'dist', 'cli.mjs');
const envMs = process.env.TW_TS_TEST_TIMEOUT_MS;
const timeoutMs = envMs === undefined ? 3 * 60_000 : Number(envMs);
if (!Number.isFinite(timeoutMs) || timeoutMs <= 0) {
  console.error(`bad TW_TS_TEST_TIMEOUT_MS: ${envMs}`);
  process.exit(2);
}
const limit = timeoutMs % 60_000 === 0
  ? `${timeoutMs / 60_000} minute${timeoutMs === 60_000 ? '' : 's'}`
  : `${timeoutMs / 1000}s`;

const args = process.argv.slice(2);
const files = args.length
  ? args.map((f) => path.resolve(f))
  : readdirSync(path.join(appDir, 'src'), { recursive: true })
      .filter((f) => /\.test\.ts$/.test(f)).sort().map((f) => path.join(appDir, 'src', f));
if (!files.length) { console.error('No app tests found'); process.exit(1); }

const killTree = (pid) => {
  if (!(pid > 0)) return;
  if (process.platform === 'win32') spawnSync('taskkill', ['/PID', String(pid), '/T', '/F'], { stdio: 'ignore', windowsHide: true });
  else { try { process.kill(-pid, 'SIGKILL'); } catch { try { process.kill(pid, 'SIGKILL'); } catch {} } }
};

// Survives a hard kill of this runner (when exit handlers do not run): stdin EOF stops the active child tree.
const WATCH = process.platform === 'win32'
  ? `const cp=require('node:child_process');let p=0,b='';process.stdin.on('data',d=>{b+=d;for(let i;(i=b.indexOf('\\n'))>=0;b=b.slice(i+1)){const s=b.slice(0,i),n=+s.slice(1);p=s[0]==='+'&&Number.isInteger(n)&&n>0?n:0;}});process.stdin.on('end',()=>{if(p>0){const q=cp.spawnSync('powershell',['-NoProfile','-NonInteractive','-Command','(Get-CimInstance Win32_Process -Filter "ProcessId='+p+'").ParentProcessId'],{encoding:'utf8',windowsHide:true});if((q.stdout||'').trim()==='${process.pid}')cp.spawnSync('taskkill',['/PID',String(p),'/T','/F'],{stdio:'ignore',windowsHide:true});}});`
  : `let p=0,b='';process.stdin.on('data',d=>{b+=d;for(let i;(i=b.indexOf('\\n'))>=0;b=b.slice(i+1)){const s=b.slice(0,i),n=+s.slice(1);p=s[0]==='+'&&Number.isInteger(n)&&n>0?n:0;}});process.stdin.on('end',()=>{if(p>0){try{process.kill(-p,'SIGKILL');}catch{}}});`;
const watcher = spawn(process.execPath, ['-e', WATCH], { stdio: ['pipe', 'ignore', 'ignore'], windowsHide: true });
watcher.on('error', () => {});
watcher.stdin.on('error', () => {});
watcher.unref();

let active = null;
const setWatch = (msg) => { try { watcher.stdin.write(msg); } catch {} };
const stopActive = () => {
  if (!active || active.exitCode !== null || active.signalCode !== null) return;
  const pid = active.pid;
  active = null;
  setWatch('-0\n');
  killTree(pid);
};
process.on('exit', stopActive);
for (const sig of ['SIGINT', 'SIGTERM', 'SIGHUP', 'SIGBREAK']) {
  process.on(sig, () => { stopActive(); process.exit(1); });
}

const ppid = process.ppid;
const parentWatch = ppid > 1 ? setInterval(() => {
  let alive = process.ppid === ppid;
  if (alive) { try { process.kill(ppid, 0); } catch (e) { alive = e.code === 'EPERM'; } }
  if (!alive) { stopActive(); process.exit(1); }
}, 500) : null;
parentWatch?.unref();

const runOne = (file) => new Promise((resolve) => {
  const rel = path.relative(appDir, file);
  const label = rel && !rel.startsWith('..') && !path.isAbsolute(rel) ? rel : file;
  const child = spawn(process.execPath, [cli, file], {
    cwd: appDir, stdio: ['ignore', 'pipe', 'pipe'], windowsHide: true, detached: process.platform !== 'win32',
  });
  active = child;
  if (child.pid) setWatch(`+${child.pid}\n`);
  let out = '', timedOut = false, settled = false;
  const clear = () => { if (active === child) { active = null; setWatch('-0\n'); } };
  const finish = (code) => { if (settled) return; settled = true; clearTimeout(timer); resolve({ label, timedOut, code, out }); };
  child.stdout.on('data', (d) => { out += d; });
  child.stderr.on('data', (d) => { out += d; });
  const timer = setTimeout(() => {
    timedOut = true;
    stopActive();
    setTimeout(() => { child.stdout.destroy(); child.stderr.destroy(); finish(null); }, 500).unref();
  }, timeoutMs);
  child.on('exit', clear);
  child.on('error', (e) => { clear(); out += e.message; finish(-1); });
  child.on('close', (code) => { clear(); finish(code); });
});

let failed = 0;
for (const file of files) {
  const r = await runOne(file);
  if (r.timedOut) {
    failed++;
    console.log(`FAIL ${r.label}: did not end in ${limit}: probably an endless loop`);
  } else if (r.code !== 0) {
    failed++;
    console.log(`FAIL ${r.label} (exit ${r.code})`);
    if (r.out.trim()) console.error(r.out.trim());
  } else {
    console.log(`PASS ${r.label}`);
  }
}
if (parentWatch) clearInterval(parentWatch);
watcher.stdin.end();
process.exitCode = failed ? 1 : 0;
