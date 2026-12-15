// T-3666: wait for a line in a file (a build's or a background job's log) instead of polling by hand or sleeping.
//   node trainworld/checks/wait.mjs <file> <pattern> <timeout-s> [--new] [--pid N] [--fail <pattern>]
// Prints the first line matching <pattern> (a regular expression, case-insensitive) and exits 0. A match already in
// the file counts, unless --new (then only lines written after the wait starts). A file not there yet is waited for.
// Exits 1 with the file's last lines on: the timeout, the process --pid ending first, or a line matching --fail
// (e.g. 'error|panicked'). The timeout is at most 170 s: a tool call still running at 180 s is moved to the
// background, so a longer job is waited for in a second call.
import { existsSync, readFileSync, statSync } from 'node:fs';
import { MARK } from './lib/progress.mjs';

const args = process.argv.slice(2), pos = [], opt = {};
for (let i = 0; i < args.length; i++) {
  if (args[i] === '--new') opt.new = true;
  else if (args[i].startsWith('--')) opt[args[i].slice(2)] = args[++i];
  else pos.push(args[i]);
}
const [file, pattern, secs] = pos;
const timeout = Number(secs);
if (!file || !pattern || !(timeout > 0)) { console.log('usage: node trainworld/checks/wait.mjs <file> <pattern> <timeout-s> [--new] [--pid N] [--fail <pattern>]'); process.exit(2); }
if (timeout > 170) { console.log(`timeout ${timeout} s is over 170 (a tool call is moved to the background at 180 s): wait again in a second call`); process.exit(2); }
const want = new RegExp(pattern, 'i'), bad = opt.fail ? new RegExp(opt.fail, 'i') : null, pid = opt.pid ? Number(opt.pid) : null;
const alive = (p) => { try { process.kill(p, 0); return true; } catch (e) { return e.code === 'EPERM'; } };
const tail = (text, n = 8) => text.trimEnd().split(/\r?\n/).slice(-n).join('\n');
function readLog() {
  try {
    const bytes = readFileSync(file);
    // Windows PowerShell redirects native output as UTF-16 with a BOM.
    return bytes[0] === 255 && bytes[1] === 254 ? bytes.toString('utf16le', 2) : bytes.toString('utf8');
  } catch { return ''; }
}

const t0 = Date.now();
let from = opt.new ? readLog().length : 0;
let last = '', grew = t0, length = 0;
for (;;) {
  let text = '';
  if (existsSync(file)) {
    text = readLog();
    if (text.length !== length) {
      length = text.length;
      try { grew = statSync(file).mtimeMs; } catch { grew = Date.now(); }
      last = text.split(/\r?\n/).findLast((line) => line.startsWith(MARK)) ?? '';
    }
    if (text.length < from) from = 0; // the file was started again
    // --new can start halfway through a marker. Keep its prefix for the filter.
    const lineStart = from ? text.lastIndexOf('\n', from - 1) + 1 : 0;
    const start = text.startsWith(MARK, lineStart) ? lineStart : from;
    for (const line of text.slice(start).split(/\r?\n/)) {
      if (line.startsWith(MARK)) continue;
      if (want.test(line)) { console.log(line.trim()); process.exit(0); }
      if (bad?.test(line)) { console.log(`failed: ${line.trim()}\n--- last lines of ${file}\n${tail(text)}`); process.exit(1); }
    }
  }
  const s = Math.round((Date.now() - t0) / 1000);
  const ended = pid && !alive(pid);
  if (ended || Date.now() - t0 > timeout * 1000) {
    const reason = ended ? `process ${pid} ended after ${s} s with no` : `timed out after ${timeout} s waiting for`;
    const age = Math.round((Date.now() - grew) / 1000);
    console.log(`${reason} "${pattern}"` + (existsSync(file)
      ? `\nlast growth ${age}s ago\n${last || 'no progress line'}\n--- last lines of ${file}\n${tail(text)}`
      : ` (${file} was never written)`));
    process.exit(1);
  }
  await new Promise((r) => setTimeout(r, 500));
}
