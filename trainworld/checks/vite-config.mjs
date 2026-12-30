// Resolve the production config before paying for WASM. A snapshot can predate this check.
import { createRequire } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [, , app = 'trainworld/app', outDir] = process.argv;
process.chdir(app);
const require = createRequire(resolve('package.json'));
try {
  const { resolveConfig } = await import(pathToFileURL(require.resolve('vite')));
  await resolveConfig({ build: { outDir } }, 'build', 'production', 'production');
} catch (error) {
  // snap8800.py prints only the last 300 characters of the build log.
  console.error(error.stack ?? error);
  console.error('Vite config failed:', error.message ?? error);
  process.exitCode = 1;
}
