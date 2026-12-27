// Tests replace browser globals and some exit explicitly, so each needs its own vite-node process via ts-test.mjs.
import { readdirSync } from 'node:fs';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { progress, runChild } from './lib/progress.mjs';

const cwd = fileURLToPath(new URL('../app/', import.meta.url));
const runner = fileURLToPath(new URL('./ts-test.mjs', import.meta.url));
const tests = readdirSync(join(cwd, 'src'), { recursive: true }).filter(f => /\.test\.tsx?$/.test(f)).sort();
if (!tests.length) throw Error('No app tests found');
const status = progress('app tests', { total: tests.length });
const failed = [];
async function lane() {
  while (tests.length) {
    const file = join('src', tests.shift());
    status.step(file);
    const { code, out } = await runChild(file, process.execPath, [runner, join(cwd, file)], { cwd });
    if (code !== 0) {
      failed.push(file);
      console.error(file, out);
    }
  }
}
await Promise.all(Array.from({ length: Math.max(1, Number(process.env.TW_CORES) || 1) }, lane));
status.done();
if (failed.length) throw Error('Failed app tests: ' + failed.join(', '));
console.log('PASS: all app tests');
